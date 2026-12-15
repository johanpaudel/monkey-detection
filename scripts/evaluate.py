"""Evaluate trained monkey detection weights across held-out slices."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

EVAL_SPLITS = ("valid", "test")
TARGET_SPECIES = (
    "Macaca mulatta",
    "Macaca assamensis",
    "Semnopithecus schistaceus",
    "Semnopithecus hector",
)


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    iy = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def normalize_predictions(raw_preds: list[dict], width: int, height: int, conf_thresh: float) -> list[dict]:
    out = []
    for p in raw_preds:
        conf = float(p.get("conf", p.get("confidence", 1.0)))
        if conf < conf_thresh:
            continue
        if "xywhn" in p:
            box = [float(v) for v in p["xywhn"]]
        elif "xyxy" in p:
            x1, y1, x2, y2 = [float(v) for v in p["xyxy"]]
            w = max(1.0, float(width))
            h = max(1.0, float(height))
            box = [(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h]
        else:
            continue
        if box[2] > 0 and box[3] > 0:
            out.append({"xywhn": box, "conf": conf})
    out.sort(key=lambda item: -item["conf"])
    return out


def match_predictions(gt_boxes: list[list[float]], preds: list[dict], iou_thresh: float) -> tuple[int, int, int, list[bool]]:
    matched_gt = [False] * len(gt_boxes)
    tp = fp = 0
    for pred in preds:
        best_iou = 0.0
        best_idx = -1
        for gi, gt in enumerate(gt_boxes):
            if matched_gt[gi]:
                continue
            ov = box_iou(pred["xywhn"], gt)
            if ov >= iou_thresh and ov > best_iou:
                best_iou = ov
                best_idx = gi
        if best_idx >= 0:
            matched_gt[best_idx] = True
            tp += 1
        else:
            fp += 1
    fn = len(gt_boxes) - tp
    return tp, fp, fn, matched_gt


def image_photometrics(path: Path) -> tuple[float, bool]:
    with Image.open(path) as im:
        rgb = np.asarray(im.resize((64, 64)), dtype=np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    return float(luma.mean()), bool(float(chroma.mean()) < 6.0)


def score_slice(uids: list[str], rows_by_uid: dict[str, dict], stats_by_uid: dict[str, dict]) -> dict:
    pos_imgs = neg_imgs = pos_hit_imgs = bg_fp_imgs = bg_fp_boxes = 0
    tp = fp = fn = gt_boxes = pred_boxes = 0
    for u in uids:
        r = rows_by_uid[u]
        st = stats_by_uid[u]
        gt_boxes += len(r["boxes"])
        pred_boxes += st["pred_count"]
        tp += st["tp"]
        fp += st["fp"]
        fn += st["fn"]
        if r["boxes"]:
            pos_imgs += 1
            if st["tp"] > 0:
                pos_hit_imgs += 1
        else:
            neg_imgs += 1
            if st["pred_count"] > 0:
                bg_fp_imgs += 1
                bg_fp_boxes += st["pred_count"]
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    return {
        "images": len(uids),
        "positives": pos_imgs,
        "backgrounds": neg_imgs,
        "gt_boxes": gt_boxes,
        "pred_boxes": pred_boxes,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "box_precision": round(prec, 4) if prec is not None else None,
        "box_recall": round(rec, 4) if rec is not None else None,
        "box_f1": round(f1, 4) if f1 is not None else None,
        "image_tp_recall": round(pos_hit_imgs / pos_imgs, 4) if pos_imgs else None,
        "bg_fp_image_rate": round(bg_fp_imgs / neg_imgs, 4) if neg_imgs else None,
        "bg_fp_boxes": bg_fp_boxes,
    }


def score_gt_box_filter(rows: list[dict], stats_by_uid: dict[str, dict], pred_fn) -> dict:
    total = matched = 0
    for r in rows:
        mg = stats_by_uid[r["uid"]]["matched_gt"]
        w, h = float(r["width"]), float(r["height"])
        for gi, box in enumerate(r["boxes"]):
            if pred_fn(r, box, w, h):
                total += 1
                if mg[gi]:
                    matched += 1
    return {
        "gt_boxes": total,
        "matched_tp": matched,
        "recall": round(matched / total, 4) if total else None,
    }


def compute_slice_report(
    rows: list[dict],
    preds_by_uid: dict[str, list[dict]],
    *,
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.25,
    imgsz: int = 960,
    photometrics: dict[str, tuple[float, bool]] | None = None,
) -> dict:
    eval_rows = [r for r in rows if r["split"] in EVAL_SPLITS]
    rows_by_uid = {r["uid"]: r for r in eval_rows}
    stats_by_uid = {}
    for r in eval_rows:
        uid = r["uid"]
        norm_preds = normalize_predictions(preds_by_uid.get(uid, []), r["width"], r["height"], conf_thresh)
        tp, fp, fn, matched_gt = match_predictions(r["boxes"], norm_preds, iou_thresh)
        stats_by_uid[uid] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_count": len(norm_preds),
            "matched_gt": matched_gt,
        }

    splits = {sp: score_slice([r["uid"] for r in eval_rows if r["split"] == sp], rows_by_uid, stats_by_uid) for sp in EVAL_SPLITS}

    species = {}
    scale_at_imgsz = {}
    spatial = {}
    for sp in EVAL_SPLITS:
        species[sp] = {
            sp_name: score_slice(
                [r["uid"] for r in eval_rows if r["split"] == sp and r["boxes"] and r["species"] == sp_name],
                rows_by_uid,
                stats_by_uid,
            )
            for sp_name in TARGET_SPECIES
        }
        sub = [r for r in eval_rows if r["split"] == sp and r["boxes"]]
        scale_at_imgsz[sp] = {
            "lt_32px": score_gt_box_filter(sub, stats_by_uid, lambda r, b, w, h: b[3] * h * (imgsz / max(w, h)) < 32.0),
            "32_to_63px": score_gt_box_filter(
                sub, stats_by_uid, lambda r, b, w, h: 32.0 <= b[3] * h * (imgsz / max(w, h)) < 64.0
            ),
            "ge_64px": score_gt_box_filter(sub, stats_by_uid, lambda r, b, w, h: b[3] * h * (imgsz / max(w, h)) >= 64.0),
            "area_lt_1pct": score_gt_box_filter(sub, stats_by_uid, lambda r, b, w, h: b[2] * b[3] < 0.01),
        }
        spatial[sp] = {
            "center_quarter": score_gt_box_filter(
                sub, stats_by_uid, lambda r, b, w, h: 0.25 <= b[0] <= 0.75 and 0.25 <= b[1] <= 0.75
            ),
            "outer_15pct_border": score_gt_box_filter(
                sub, stats_by_uid, lambda r, b, w, h: b[0] < 0.15 or b[0] > 0.85 or b[1] < 0.15 or b[1] > 0.85
            ),
        }

    bg_sources = defaultdict(list)
    for r in eval_rows:
        if not r["boxes"]:
            bg_sources[r["source"]].append(r["uid"])
    background_sources = {
        src: score_slice(uids, rows_by_uid, stats_by_uid) for src, uids in sorted(bg_sources.items())
    }

    photometric_slices = {}
    if photometrics:
        for sp in EVAL_SPLITS:
            dark_uids = [
                r["uid"] for r in eval_rows if r["split"] == sp and photometrics.get(r["uid"], (999.0, False))[0] < 55.0
            ]
            mono_uids = [
                r["uid"] for r in eval_rows if r["split"] == sp and photometrics.get(r["uid"], (999.0, False))[1]
            ]
            photometric_slices[sp] = {
                "dark_luma_lt_55": score_slice(dark_uids, rows_by_uid, stats_by_uid),
                "monochrome_ir": score_slice(mono_uids, rows_by_uid, stats_by_uid),
            }

    return {
        "config": {"iou_thresh": iou_thresh, "conf_thresh": conf_thresh, "imgsz": imgsz},
        "splits": splits,
        "species": species,
        "scale_at_imgsz": scale_at_imgsz,
        "spatial": spatial,
        "photometrics": photometric_slices,
        "background_sources": background_sources,
    }


def predict_with_model(dataset_dir: Path, rows: list[dict], model_path: Path, imgsz: int, conf: float) -> dict[str, list[dict]]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    eval_rows = [r for r in rows if r["split"] in EVAL_SPLITS]
    preds_by_uid: dict[str, list[dict]] = {}
    for idx in range(0, len(eval_rows), 16):
        batch = eval_rows[idx : idx + 16]
        paths = [str(dataset_dir / r["split"] / "images" / f"{r['uid']}.jpg") for r in batch]
        results = model.predict(paths, imgsz=imgsz, conf=conf, verbose=False)
        for r, res in zip(batch, results):
            preds_by_uid[r["uid"]] = [
                {"xywhn": [float(v) for v in b.xywhn[0].tolist()], "conf": float(b.conf.item())}
                for b in res.boxes
            ]
    return preds_by_uid


def load_predictions_jsonl(path: Path) -> dict[str, list[dict]]:
    preds = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            preds[item["uid"]] = item.get("predictions", [])
    return preds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data"))
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", type=Path, help="Trained YOLO weights (.pt) to evaluate on valid and test")
    src.add_argument("--predictions", type=Path, help="Precomputed predictions JSONL (uid, predictions)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation.json"))
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in (args.dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_rows = [r for r in rows if r["split"] in EVAL_SPLITS]

    with ThreadPoolExecutor(6) as pool:
        pvals = list(pool.map(
            lambda r: image_photometrics(args.dataset / r["split"] / "images" / f"{r['uid']}.jpg"),
            eval_rows,
        ))
    photometrics = {r["uid"]: pv for r, pv in zip(eval_rows, pvals)}

    if args.model is not None:
        preds = predict_with_model(args.dataset, rows, args.model, args.imgsz, args.conf)
    else:
        preds = load_predictions_jsonl(args.predictions)

    report = compute_slice_report(
        rows, preds, iou_thresh=args.iou, conf_thresh=args.conf, imgsz=args.imgsz, photometrics=photometrics
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
