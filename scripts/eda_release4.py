"""Generate deep aggregate EDA metrics, anomaly cache, and SVG dashboard for Release 4."""
import json
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path("data")
UNIFIED = DATA / "unified"
FIELD_RAW = DATA / "raw/field_collection"
CACHE_OUT = DATA / "cache/eda_anomalies_r4.json"
JSON_OUT = Path("docs/eda-release-4-deep.json")
SVG_OUT = Path("docs/eda-release-4.svg")

SPLITS = ("train", "valid", "test", "research")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def pair_iou(b1: list[float], b2: list[float]) -> float:
    x1a, y1a, x2a, y2a = b1[0] - b1[2] / 2, b1[1] - b1[3] / 2, b1[0] + b1[2] / 2, b1[1] + b1[3] / 2
    x1b, y1b, x2b, y2b = b2[0] - b2[2] / 2, b2[1] - b2[3] / 2, b2[0] + b2[2] / 2, b2[1] + b2[3] / 2
    inter = max(0.0, min(x2a, x2b) - max(x1a, x1b)) * max(0.0, min(y2a, y2b) - max(y1a, y1b))
    if inter <= 0.0:
        return 0.0
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / max(1e-9, union)


def image_photometrics(row: dict) -> tuple[float, float, bool]:
    path = UNIFIED / row["split"] / "images" / (row["uid"] + ".jpg")
    with Image.open(path) as im:
        thumb = im.resize((64, 64))
        rgb = np.asarray(thumb, dtype=np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    return float(luma.mean()), float(luma.std()), bool(float(chroma.mean()) < 6.0)


def pcts(arr: np.ndarray, qs: list[int]) -> dict:
    if not len(arr):
        return {}
    vals = np.percentile(arr, qs)
    return {f"p{q:02d}": round(float(v), 2) for q, v in zip(qs, vals)}


def summarize_photometrics(sub: list[dict]) -> dict:
    if not sub:
        return {"count": 0}
    lumas = np.array([r["_luma"] for r in sub])
    stds = np.array([r["_std"] for r in sub])
    dark = sum(1 for r in sub if r["_luma"] < 55.0)
    mono = sum(1 for r in sub if r["_mono"])
    return {
        "count": len(sub),
        "luma": pcts(lumas, [10, 50, 90]),
        "contrast_std": pcts(stds, [10, 50, 90]),
        "dark_below_55": dark,
        "dark_pct": round(100.0 * dark / len(sub), 2),
        "monochrome_ir": mono,
        "monochrome_pct": round(100.0 * mono / len(sub), 2),
    }


def analyze_split(sub: list[dict]) -> dict:
    pos = [r for r in sub if r["boxes"]]
    neg = [r for r in sub if not r["boxes"]]
    widths = np.array([r["width"] for r in sub], dtype=np.float64)
    heights = np.array([r["height"] for r in sub], dtype=np.float64)
    short_sides = np.minimum(widths, heights)
    long_sides = np.maximum(widths, heights)
    megapixels = (widths * heights) / 1e6
    ars = widths / np.maximum(1.0, heights)

    box_areas_pct = []
    box_ar = []
    px_h_by_sz = {640: [], 960: [], 1280: []}
    cxs, cys = [], []
    edge_touching = 0
    grid_counts = [[0, 0, 0] for _ in range(3)]
    b_per_pos = [len(r["boxes"]) for r in pos]

    for r in pos:
        w, h = float(r["width"]), float(r["height"])
        for cx, cy, bw, bh in r["boxes"]:
            box_areas_pct.append(bw * bh * 100.0)
            box_ar.append((bw * w) / max(1e-6, bh * h))
            for sz in (640, 960, 1280):
                px_h_by_sz[sz].append(bh * h * (sz / max(w, h)))
            cxs.append(cx)
            cys.append(cy)
            if (cx - bw / 2 <= 0.005) or (cx + bw / 2 >= 0.995) or (cy - bh / 2 <= 0.005) or (cy + bh / 2 >= 0.995):
                edge_touching += 1
            gx = min(2, max(0, int(cx * 3)))
            gy = min(2, max(0, int(cy * 3)))
            grid_counts[gy][gx] += 1

    ba = np.array(box_areas_pct)
    bar = np.array(box_ar)
    cx_arr = np.array(cxs)
    cy_arr = np.array(cys)

    def px_bands(vals: list[float]) -> dict:
        if not vals:
            return {"lt_16": 0, "16_to_31": 0, "32_to_63": 0, "ge_64": 0}
        a = np.array(vals)
        return {
            "lt_16": int(np.sum(a < 16.0)),
            "16_to_31": int(np.sum((a >= 16.0) & (a < 32.0))),
            "32_to_63": int(np.sum((a >= 32.0) & (a < 64.0))),
            "ge_64": int(np.sum(a >= 64.0)),
        }

    contrib_counts = Counter(r["contributor"] for r in sub if r.get("contributor"))
    attributed = sum(contrib_counts.values())

    return {
        "images": len(sub),
        "positives": len(pos),
        "backgrounds": len(neg),
        "positive_pct": round(100.0 * len(pos) / max(1, len(sub)), 2),
        "boxes": len(box_areas_pct),
        "boxes_per_positive": {
            "1": sum(x == 1 for x in b_per_pos),
            "2": sum(x == 2 for x in b_per_pos),
            "3_to_4": sum(3 <= x <= 4 for x in b_per_pos),
            "5_plus": sum(x >= 5 for x in b_per_pos),
            "max": max(b_per_pos) if b_per_pos else 0,
        },
        "image_geometry": {
            "short_side_px": pcts(short_sides, [10, 50, 90]),
            "long_side_px": pcts(long_sides, [10, 50, 90]),
            "megapixels": pcts(megapixels, [10, 50, 90]),
            "square_ar": int(np.sum((ars >= 0.98) & (ars <= 1.02))),
            "square_pct": round(100.0 * float(np.mean((ars >= 0.98) & (ars <= 1.02))), 2),
            "landscape": int(np.sum(ars > 1.02)),
            "portrait": int(np.sum(ars < 0.98)),
            "widescreen_16_9_plus": int(np.sum(ars >= 1.65)),
        },
        "box_geometry": {
            "area_pct_quantiles": pcts(ba, [5, 10, 25, 50, 75, 90, 95]),
            "scale_bands": {
                "tiny_lt_0_25pct": int(np.sum(ba < 0.25)),
                "small_0_25_to_1pct": int(np.sum((ba >= 0.25) & (ba < 1.0))),
                "medium_1_to_10pct": int(np.sum((ba >= 1.0) & (ba < 10.0))),
                "large_10_to_50pct": int(np.sum((ba >= 10.0) & (ba < 50.0))),
                "closeup_ge_50pct": int(np.sum(ba >= 50.0)),
            },
            "box_aspect_ratio": pcts(bar, [10, 50, 90]),
            "edge_touching_boxes": edge_touching,
            "edge_touching_pct": round(100.0 * edge_touching / max(1, len(box_areas_pct)), 2),
            "apparent_height_px_letterboxed": {str(sz): px_bands(vals) for sz, vals in px_h_by_sz.items()},
        },
        "spatial_distribution": {
            "center_50pct_box_share": round(
                100.0 * float(np.mean((cx_arr >= 0.25) & (cx_arr <= 0.75) & (cy_arr >= 0.25) & (cy_arr <= 0.75))), 2
            ) if len(cx_arr) else 0.0,
            "outer_15pct_margin_share": round(
                100.0 * float(np.mean((cx_arr < 0.15) | (cx_arr > 0.85) | (cy_arr < 0.15) | (cy_arr > 0.85))), 2
            ) if len(cx_arr) else 0.0,
            "grid_3x3_counts": grid_counts,
        },
        "photometrics": {
            "all": summarize_photometrics(sub),
            "positives": summarize_photometrics(pos),
            "backgrounds": summarize_photometrics(neg),
        },
        "annotations": dict(Counter(r.get("annotation") for r in sub)),
        "r4_methods": dict(Counter(r.get("method", "pre-R4") for r in sub)),
        "species": dict(Counter(r["species"] for r in pos)),
        "sources": dict(Counter(r["source"] for r in sub)),
        "contexts_top12": dict(Counter(r.get("context", "") for r in sub).most_common(12)),
        "regions": dict(Counter(r.get("region", "none") for r in sub)),
        "sites": dict(Counter(r["site"] for r in sub if r.get("site"))),
        "contributors": {
            "attributed_images": attributed,
            "unique_contributors": len(contrib_counts),
            "top1_images": contrib_counts.most_common(1)[0][1] if contrib_counts else 0,
            "top5_images": sum(n for _, n in contrib_counts.most_common(5)),
            "top5_share_of_attributed_pct": round(
                100.0 * sum(n for _, n in contrib_counts.most_common(5)) / max(1, attributed), 2
            ),
        },
    }


def field_collection_funnel(rows: list[dict]) -> dict:
    files = {}
    for stem in ("inat", "regional", "temples", "night", "sites"):
        p = FIELD_RAW / f"{stem}.json"
        if p.exists():
            files[stem] = len(read_json(p))
    downloaded_jpgs = len(list((FIELD_RAW / "images").glob("*.jpg"))) if (FIELD_RAW / "images").exists() else 0
    boxes_json = read_json(FIELD_RAW / "boxes.json") if (FIELD_RAW / "boxes.json").exists() else {}
    reviewed = read_json(FIELD_RAW / "reviewed.json") if (FIELD_RAW / "reviewed.json").exists() else {}
    added_r4 = [r for r in rows if r.get("release") == 4]
    added_photos = [r for r in added_r4 if r["uid"].startswith("field4_")]
    added_primat = [r for r in added_r4 if r["source"] == "PriMAT"]
    return {
        "query_records_by_file": files,
        "downloaded_jpgs": downloaded_jpgs,
        "yoloworld_processed": len(boxes_json),
        "yoloworld_with_proposals": sum(1 for v in boxes_json.values() if v.get("objects")),
        "reviewed_kept_candidates": len(reviewed),
        "final_r4_additions_total": len(added_r4),
        "final_r4_photos": len(added_photos),
        "final_r4_primat_frames": len(added_primat),
        "final_r4_boxes": sum(len(r["boxes"]) for r in added_r4),
        "final_r4_by_split": dict(Counter(r["split"] for r in added_r4)),
        "final_r4_by_method": dict(Counter(r.get("method", "PriMAT") for r in added_r4)),
    }


def release_history() -> dict:
    out = {}
    r1 = read_json(Path("docs/eda.json"))
    out["release_1"] = {
        "total_images": r1["total"]["images"],
        "positives": r1["total"]["positives"],
        "backgrounds": r1["total"]["negatives"],
        "boxes": r1["total"]["boxes"],
        "train": r1["splits"]["train"]["images"],
        "valid": r1["splits"]["valid"]["images"],
        "test": r1["splits"]["test"]["images"],
        "research": 0,
    }
    for key, path in [("release_2", Path("docs/eda-release-2.json")),
                      ("release_3", Path("docs/eda-release-3.json")),
                      ("release_4", Path("docs/eda-release-4.json"))]:
        d = read_json(path)
        out[key] = {
            "total_images": d["all"]["images"],
            "default_images": d["default"]["images"],
            "positives": d["all"]["positives"],
            "backgrounds": d["all"]["backgrounds"],
            "boxes": d["all"]["boxes"],
            "below_1pct": d["all"]["below_1pct"],
            "below_quarter_pct": d["all"]["below_quarter_pct"],
            "drafts": d["all"]["drafts"],
            "train": d["splits"]["train"]["images"],
            "valid": d["splits"]["valid"]["images"],
            "test": d["splits"]["test"]["images"],
            "research": d["splits"]["research"]["images"],
        }
    return out


def render_svg(deep: dict) -> str:
    splits = deep["splits_deep"]
    train_s, valid_s, test_s, res_s = splits["train"], splits["valid"], splits["test"], splits["research"]
    def_s = splits["default"]

    # Colors
    bg = "#f5f7f3"
    card = "#ffffff"
    border = "#d5dfd9"
    ink = "#162f2a"
    muted = "#486660"
    teal = "#0b7a6e"
    gold = "#e5a93c"
    slate = "#9db5ae"
    coral = "#c95b3c"
    indigo = "#355c7d"

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="680" viewBox="0 0 1080 680">',
        '<title>Pokhara monkey detection · Release 4 Exploratory Data Analysis</title>',
        f'<rect width="1080" height="680" fill="{bg}"/>',
        f'<text x="36" y="40" font-family="Arial,sans-serif" font-size="13" font-weight="700" letter-spacing="1.5" fill="{teal}">POKHARA MONKEY DETECTION · RELEASE 4 EDA</text>',
        f'<text x="36" y="72" font-family="Arial,sans-serif" font-size="26" font-weight="700" fill="{ink}">4,973 image–label pairs: scale, species, and shortcut risks</text>',
        f'<text x="36" y="96" font-family="Arial,sans-serif" font-size="14" fill="{muted}">Default YAML: {def_s["images"]:,} images ({def_s["positives"]:,} pos / {def_s["backgrounds"]:,} bg) · Research holdout: {res_s["images"]:,} NC images · Drafts: {splits["all"]["annotations"].get("draft", 0):,}</text>',
    ]

    def txt(x, y, s, size=13, weight=400, color=ink, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def rect(x, y, w, h, fill, rx=0, stroke=None):
        st = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
        rx_a = f' rx="{rx}"' if rx else ""
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{h:.1f}" fill="{fill}"{rx_a}{st}/>')

    # Four panel cards
    panels = [(36, 118, 492, 250), (552, 118, 492, 250), (36, 392, 492, 256), (552, 392, 492, 256)]
    for x, y, w, h in panels:
        rect(x, y, w, h, card, rx=10, stroke=border)

    # Panel 1: Partition composition (verified pos, draft pos, backgrounds)
    txt(58, 148, "1. Partition composition (verified vs draft vs background)", 15, 700)
    max_img = max(s["images"] for s in (train_s, valid_s, test_s, res_s))
    bar_w = 275.0
    for idx, (label, s) in enumerate([("Train", train_s), ("Valid", valid_s), ("Test", test_s), ("Research", res_s)]):
        y = 178 + idx * 42
        drafts = s["annotations"].get("draft", 0)
        ver_pos = max(0, s["positives"] - drafts)
        bgs = s["backgrounds"]
        txt(58, y + 17, label, 13, 700)
        x0 = 135.0
        w_ver = ver_pos * bar_w / max_img
        w_drf = drafts * bar_w / max_img
        w_bg = bgs * bar_w / max_img
        rect(x0, y, w_ver, 22, teal)
        rect(x0 + w_ver, y, w_drf, 22, indigo)
        rect(x0 + w_ver + w_drf, y, w_bg, 22, gold)
        txt(x0 + w_ver + w_drf + w_bg + 8, y + 16, f'{s["images"]:,} ({s["boxes"]:,} bx)', 12, 700, muted)
    # Legend P1
    for lx, col, lbl in [(58, teal, "Verified pos"), (170, indigo, "Draft pos"), (272, gold, "Background")]:
        rect(lx, 342, 12, 12, col, rx=2)
        txt(lx + 17, 353, lbl, 12, 400, muted)

    # Panel 2: Target species distribution (Default vs Research)
    txt(574, 148, "2. Target species images: Default vs Research (NC)", 15, 700)
    sp_rows = [
        ("M. mulatta", def_s["species"].get("Macaca mulatta", 0), res_s["species"].get("Macaca mulatta", 0)),
        ("M. assamensis", def_s["species"].get("Macaca assamensis", 0), res_s["species"].get("Macaca assamensis", 0)),
        ("S. schistaceus", def_s["species"].get("Semnopithecus schistaceus", 0), res_s["species"].get("Semnopithecus schistaceus", 0)),
        ("S. hector", def_s["species"].get("Semnopithecus hector", 0), res_s["species"].get("Semnopithecus hector", 0)),
    ]
    max_sp = max(d + r for _, d, r in sp_rows)
    sp_w = 240.0
    for idx, (sp_name, d_n, r_n) in enumerate(sp_rows):
        y = 178 + idx * 42
        txt(574, y + 17, sp_name, 13, 700)
        x0 = 695.0
        wd = d_n * sp_w / max_sp
        wr = r_n * sp_w / max_sp
        rect(x0, y, wd, 22, teal)
        rect(x0 + wd, y, wr, 22, coral)
        txt(x0 + wd + wr + 8, y + 16, f"{d_n} + {r_n}", 12, 700, muted)
    for lx, col, lbl in [(574, teal, "Default (train+val+test)"), (744, coral, "Research only (NC)")]:
        rect(lx, 342, 12, 12, col, rx=2)
        txt(lx + 17, 353, lbl, 12, 400, muted)

    # Panel 3: Train apparent box height at imgsz 640 vs 1280
    txt(58, 422, "3. Train box height @640 vs @1280 (CCTV small-target gap)", 15, 700)
    h640 = train_s["box_geometry"]["apparent_height_px_letterboxed"]["640"]
    h1280 = train_s["box_geometry"]["apparent_height_px_letterboxed"]["1280"]
    tot_tr_bx = max(1, train_s["boxes"])
    bands = [("<16 px", "lt_16"), ("16–31 px", "16_to_31"), ("32–63 px", "32_to_63"), (">=64 px", "ge_64")]
    bw_max = 265.0
    for idx, (blbl, bkey) in enumerate(bands):
        y = 446 + idx * 44
        txt(58, y + 20, blbl, 13, 700)
        x0 = 138.0
        v640 = h640[bkey]
        v1280 = h1280[bkey]
        rect(x0, y + 2, v640 * bw_max / tot_tr_bx, 13, coral)
        rect(x0, y + 18, v1280 * bw_max / tot_tr_bx, 13, teal)
        txt(x0 + max(v640, v1280) * bw_max / tot_tr_bx + 8, y + 13, f"@640: {v640} ({100*v640/tot_tr_bx:.1f}%)", 11, 400, muted)
        txt(x0 + max(v640, v1280) * bw_max / tot_tr_bx + 8, y + 29, f"@1280: {v1280} ({100*v1280/tot_tr_bx:.1f}%)", 11, 400, muted)
    for lx, col, lbl in [(58, coral, "imgsz=640"), (160, teal, "imgsz=1280")]:
        rect(lx, 624, 12, 12, col, rx=2)
        txt(lx + 17, 635, lbl, 12, 400, muted)

    # Panel 4: Domain-shift & shortcut risks (%)
    txt(574, 422, "4. Key domain-shift and shortcut risk indicators (%)", 15, 700)
    dark_tr_neg = 100.0 * train_s["photometrics"]["backgrounds"]["dark_below_55"] / max(
        1, train_s["photometrics"]["all"]["dark_below_55"]
    )
    mono_te_neg = 100.0 * test_s["photometrics"]["backgrounds"]["monochrome_ir"] / max(
        1, test_s["photometrics"]["all"]["monochrome_ir"]
    )
    risks = [
        ("Center-box bias [0.25..0.75]^2", def_s["spatial_distribution"]["center_50pct_box_share"], indigo),
        ("Train square (1:1) images", train_s["image_geometry"]["square_pct"], slate),
        ("Valid square (1:1) images", valid_s["image_geometry"]["square_pct"], teal),
        ("Dark train frames = negative", dark_tr_neg, coral),
        ("Mono/IR test frames = negative", mono_te_neg, gold),
    ]
    rw_max = 200.0
    for idx, (rlbl, rpct, rcol) in enumerate(risks):
        y = 452 + idx * 36
        txt(574, y + 15, rlbl, 12, 400)
        x0 = 785.0
        rect(x0, y + 2, rw_max, 16, "#edf2ef", rx=3)
        rect(x0, y + 2, rpct * rw_max / 100.0, 16, rcol, rx=3)
        txt(x0 + rw_max + 8, y + 15, f"{rpct:.1f}%", 12, 700, ink)

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main():
    rows = [json.loads(line) for line in (UNIFIED / "manifest.jsonl").open(encoding="utf-8")]
    with ThreadPoolExecutor(6) as pool:
        pstats = list(pool.map(image_photometrics, rows))
    for r, (lm, sd, mono) in zip(rows, pstats):
        r["_luma"] = lm
        r["_std"] = sd
        r["_mono"] = mono

    # Intra-image overlapping boxes & anomalies
    iou_gt_70 = []
    iou_50_70 = []
    for r in rows:
        bxs = r["boxes"]
        for i in range(len(bxs)):
            for j in range(i + 1, len(bxs)):
                iou = pair_iou(bxs[i], bxs[j])
                if iou > 0.70:
                    iou_gt_70.append({"uid": r["uid"], "split": r["split"], "source": r["source"],
                                      "annotation": r.get("annotation"), "iou": round(iou, 4), "boxes": [bxs[i], bxs[j]]})
                elif iou > 0.50:
                    iou_50_70.append({"uid": r["uid"], "split": r["split"], "source": r["source"],
                                      "annotation": r.get("annotation"), "iou": round(iou, 4), "boxes": [bxs[i], bxs[j]]})

    splits_deep = {sp: analyze_split([r for r in rows if r["split"] == sp]) for sp in SPLITS}
    splits_deep["default"] = analyze_split([r for r in rows if r["split"] != "research"])
    splits_deep["all"] = analyze_split(rows)

    site_splits = defaultdict(Counter)
    for r in rows:
        if r.get("site"):
            site_splits[r["site"]][r["split"]] += 1

    deep = {
        "release": 4,
        "release_progression": release_history(),
        "field_collection_funnel": field_collection_funnel(rows),
        "splits_deep": splits_deep,
        "anomaly_summary": {
            "intra_image_iou_gt_0_70": len(iou_gt_70),
            "intra_image_iou_0_50_to_0_70": len(iou_50_70),
            "site_split_overlap": {k: dict(v) for k, v in site_splits.items()},
            "valid_share_of_default_pct": round(100.0 * splits_deep["valid"]["images"] / splits_deep["default"]["images"], 2),
            "valid_draft_images": splits_deep["valid"]["annotations"].get("draft", 0),
            "test_draft_images": splits_deep["test"]["annotations"].get("draft", 0),
        },
    }

    JSON_OUT.write_text(json.dumps(deep, indent=2) + "\n", encoding="utf-8")
    svg_text = render_svg(deep)
    ET.fromstring(svg_text)
    SVG_OUT.write_text(svg_text, encoding="utf-8")

    anomalies = {
        "intra_image_iou_gt_0_70": iou_gt_70,
        "intra_image_iou_0_50_to_0_70": iou_50_70,
        "valid_draft_uids": sorted(r["uid"] for r in rows if r["split"] == "valid" and r.get("annotation") == "draft"),
        "test_draft_uids": sorted(r["uid"] for r in rows if r["split"] == "test" and r.get("annotation") == "draft"),
        "swayambhunath_valid_uids": sorted(r["uid"] for r in rows if r.get("site") == "Swayambhunath" and r["split"] == "valid"),
    }
    CACHE_OUT.parent.mkdir(parents=True, exist_ok=True)
    CACHE_OUT.write_text(json.dumps(anomalies, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {JSON_OUT}, {SVG_OUT}, and {CACHE_OUT} ({len(rows)} records)")


if __name__ == "__main__":
    main()
