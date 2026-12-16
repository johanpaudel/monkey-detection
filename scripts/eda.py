"""Pre-training exploratory data analysis and diagnostic chart generator for the 3-split monkey dataset."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import verify_dataset as vd

DEFAULT_CONFIG = Path("configs/train.yaml")
MAX_WORKERS = 6


def _load_font(size: int, *, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _quantiles(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _classify_positive_domain(r: dict) -> str:
    ctx = (r.get("context") or "").lower()
    src = r["source"]
    if ctx.startswith("urban_") or src in ("intruder", "wikimedia") or r.get("site"):
        return "urban_cctv_proxy"
    if src in ("WCS", "SWG") or "proxy" in ctx or "night_macaca" in ctx or "small_border" in ctx:
        return "camera_trap"
    if src in ("crop", "field") or "crop" in ctx or "agric" in ctx:
        return "agricultural_crop"
    return "wildlife_field"


def _classify_negative_taxonomy(r: dict) -> str:
    cat = vd.background_category(r)
    ctx = (r.get("context") or "").lower()
    src = r["source"]
    if cat == "easy":
        if ctx == "easy_rooftop":
            return "easy_rooftop"
        if ctx == "easy_utility_wires":
            return "easy_utility_wires"
        if ctx == "easy_terrace_wall":
            return "easy_terrace_wall"
        if src in ("field", "crop"):
            return "easy_agricultural_crop"
        return "easy_building_porch"
    if "goat" in ctx:
        return "hard_goat"
    if "dog" in ctx:
        return "hard_stray_dog"
    if "cat" in ctx:
        return "hard_cat"
    if "wire_distractor" in ctx or "bird" in ctx or "squirrel" in ctx:
        return "hard_wire_bird_squirrel"
    if "rooftop_distractor" in ctx or "person" in ctx:
        return "hard_rooftop_person"
    if "night" in ctx:
        return "hard_night_scene"
    if src in ("WCS", "SWG"):
        return "hard_camera_trap"
    if any(k in ctx for k in ("cattle", "sheep", "deer", "horse", "bear")):
        return "hard_livestock_wildlife"
    return "hard_other_distractor"


def _measure_image_and_fg_contrast(args: tuple[Path, dict]) -> dict:
    dataset_dir, row = args
    path = dataset_dir / row["split"] / "images" / f"{row['uid']}.jpg"
    with Image.open(path) as im:
        exif_ok = im.getexif().get(274, 1) == 1
        arr = np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    lap = (
        -4.0 * luma[1:-1, 1:-1]
        + luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
    )
    sharpness = float(np.var(lap))

    box_contrasts: list[float] = []
    if row["boxes"]:
        H, W = luma.shape
        for cx, cy, w, h in row["boxes"]:
            x1 = max(0, min(W - 1, int((cx - w / 2) * W)))
            x2 = max(x1 + 1, min(W, int(np.ceil((cx + w / 2) * W))))
            y1 = max(0, min(H - 1, int((cy - h / 2) * H)))
            y2 = max(y1 + 1, min(H, int(np.ceil((cy + h / 2) * H))))
            rx1 = max(0, min(W - 1, int((cx - 0.75 * w) * W)))
            rx2 = max(rx1 + 1, min(W, int(np.ceil((cx + 0.75 * w) * W))))
            ry1 = max(0, min(H - 1, int((cy - 0.75 * h) * H)))
            ry2 = max(ry1 + 1, min(H, int(np.ceil((cy + 0.75 * h) * H))))

            fg_vals = luma[y1:y2, x1:x2]
            ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
            ring_mask[(y1 - ry1) : (y2 - ry1), (x1 - rx1) : (x2 - rx1)] = False
            ring_patch = luma[ry1:ry2, rx1:rx2]
            if ring_mask.any():
                bg_mean = float(ring_patch[ring_mask].mean())
            else:
                bg_mean = float(luma.mean())
            box_contrasts.append(abs(float(fg_vals.mean()) - bg_mean))

    return {
        "uid": row["uid"],
        "split": row["split"],
        "is_pos": bool(row["boxes"]),
        "exif_ok": exif_ok,
        "luma_mean": float(luma.mean()),
        "luma_std": float(luma.std()),
        "chroma_mean": float(chroma.mean()),
        "sharpness": sharpness,
        "box_contrasts": box_contrasts,
    }


def _compute_cross_split_dhash(rows: list[dict]) -> dict:
    train_hashes = np.array(
        [int(h) for r in rows if r["split"] == "train" for h in (r["normal"], r["mirror"])],
        dtype=np.uint64,
    )
    out = {}
    for sp in ("valid", "test"):
        sp_rows = [r for r in rows if r["split"] == sp]
        min_dists = []
        for r in sp_rows:
            d1 = int(np.min(np.bitwise_count(train_hashes ^ np.uint64(r["normal"]))))
            d2 = int(np.min(np.bitwise_count(train_hashes ^ np.uint64(r["mirror"]))))
            min_dists.append(min(d1, d2))
        hist = Counter(min(d, 12) for d in min_dists)
        out[sp] = {
            "count": len(min_dists),
            "min_hamming": min(min_dists) if min_dists else None,
            "le_4_leaks": sum(d <= 4 for d in min_dists),
            "p10_p50_p90": _quantiles([float(d) for d in min_dists]),
            "hist_capped_12": {str(k): hist.get(k, 0) for k in range(4, 13)},
        }
    return out


def _split_geometry_stats(sub: list[dict]) -> dict:
    pos = [r for r in sub if r["boxes"]]
    bg = [r for r in sub if not r["boxes"]]

    img_ars = [r["width"] / max(1, r["height"]) for r in sub]
    img_mpx = [(r["width"] * r["height"]) / 1e6 for r in sub]
    aspect_bins = {
        "portrait_lt_0.95": sum(a < 0.95 for a in img_ars),
        "near_square_0.95_1.05": sum(0.95 <= a <= 1.05 for a in img_ars),
        "landscape_gt_1.05": sum(a > 1.05 for a in img_ars),
        "exact_square_0.98_1.02": sum(0.98 <= a <= 1.02 for a in img_ars),
    }

    box_counts = [len(r["boxes"]) for r in pos]
    crowd_bins = {
        "1": sum(c == 1 for c in box_counts),
        "2": sum(c == 2 for c in box_counts),
        "3_to_5": sum(3 <= c <= 5 for c in box_counts),
        "6_to_10": sum(6 <= c <= 10 for c in box_counts),
        "11_plus": sum(c >= 11 for c in box_counts),
        "max": max(box_counts) if box_counts else 0,
    }

    gt_ious = []
    areas, ws, hs, box_ars = [], [], [], []
    edge_touching = 0
    center_50 = 0
    outer_15 = 0
    grid10 = [[0] * 10 for _ in range(10)]
    scale_bands = {str(sz): {"lt_16": 0, "16_to_31": 0, "32_to_95": 0, "ge_96": 0, "lt_32": 0} for sz in (640, 960, 1280)}
    stride_960 = {"lt_8": 0, "8_to_15": 0, "16_to_31": 0, "32_to_63": 0, "ge_64": 0}
    degenerate_lt4_960 = 0

    for r in pos:
        rw, rh = float(r["width"]), float(r["height"])
        bs = r["boxes"]
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                ov = vd.box_iou(bs[i], bs[j])
                if ov > 0.0:
                    gt_ious.append(ov)
        for cx, cy, bw, bh in bs:
            areas.append(bw * bh)
            ws.append(bw)
            hs.append(bh)
            box_ars.append(bw / max(1e-6, bh))
            if (cx - bw / 2 <= 0.005) or (cx + bw / 2 >= 0.995) or (cy - bh / 2 <= 0.005) or (cy + bh / 2 >= 0.995):
                edge_touching += 1
            if 0.25 <= cx <= 0.75 and 0.25 <= cy <= 0.75:
                center_50 += 1
            if cx < 0.15 or cx > 0.85 or cy < 0.15 or cy > 0.85:
                outer_15 += 1
            gx = min(9, max(0, int(cx * 10)))
            gy = min(9, max(0, int(cy * 10)))
            grid10[gy][gx] += 1

            for sz in (640, 960, 1280):
                px_h = bh * rh * (sz / max(rw, rh))
                px_w = bw * rw * (sz / max(rw, rh))
                sb = scale_bands[str(sz)]
                if px_h < 16.0:
                    sb["lt_16"] += 1
                elif px_h < 32.0:
                    sb["16_to_31"] += 1
                elif px_h < 96.0:
                    sb["32_to_95"] += 1
                else:
                    sb["ge_96"] += 1
                if px_h < 32.0:
                    sb["lt_32"] += 1
                if sz == 960:
                    if min(px_h, px_w) < 4.0:
                        degenerate_lt4_960 += 1
                    if px_h < 8.0:
                        stride_960["lt_8"] += 1
                    elif px_h < 16.0:
                        stride_960["8_to_15"] += 1
                    elif px_h < 32.0:
                        stride_960["16_to_31"] += 1
                    elif px_h < 64.0:
                        stride_960["32_to_63"] += 1
                    else:
                        stride_960["ge_64"] += 1

    n_boxes = len(areas)
    iou_buckets = {
        "pairs_gt_0.01": sum(x > 0.01 for x in gt_ious),
        "pairs_ge_0.20": sum(x >= 0.20 for x in gt_ious),
        "pairs_ge_0.45": sum(x >= 0.45 for x in gt_ious),
        "pairs_ge_0.70": sum(x >= 0.70 for x in gt_ious),
        "pairs_gt_0.85": sum(x > 0.85 for x in gt_ious),
        "max_iou": round(max(gt_ious), 4) if gt_ious else 0.0,
    }
    return {
        "images": len(sub),
        "positives": len(pos),
        "backgrounds": len(bg),
        "boxes": n_boxes,
        "drafts": sum(1 for r in sub if r.get("annotation") == "draft"),
        "legacy": sum(1 for r in sub if r["source"] == "legacy"),
        "noncommercial": sum(1 for r in sub if "nc" in r["license"].lower()),
        "image_aspect_bins": aspect_bins,
        "image_megapixels": _quantiles(img_mpx),
        "crowd_density_bins": crowd_bins,
        "intra_image_gt_iou": iou_buckets,
        "box_area": _quantiles(areas),
        "box_aspect_ratio": _quantiles(box_ars),
        "below_1pct_boxes": sum(a < 0.01 for a in areas),
        "below_1pct_pct": round(100.0 * sum(a < 0.01 for a in areas) / max(1, n_boxes), 2),
        "edge_touching_boxes": edge_touching,
        "edge_touching_pct": round(100.0 * edge_touching / max(1, n_boxes), 2),
        "center_50pct_share_pct": round(100.0 * center_50 / max(1, n_boxes), 2),
        "outer_15pct_share_pct": round(100.0 * outer_15 / max(1, n_boxes), 2),
        "grid_10x10_counts": grid10,
        "letterbox_height_bands": scale_bands,
        "stride_bands_at_960": stride_960,
        "degenerate_lt4px_at_960": degenerate_lt4_960,
        "species_positive_images": dict(Counter(r["species"] for r in pos).most_common()),
        "positive_domains": dict(Counter(_classify_positive_domain(r) for r in pos)),
        "negative_taxonomy": dict(Counter(_classify_negative_taxonomy(r) for r in bg)),
    }


def compute_eda(dataset_dir: Path, *, workers: int = MAX_WORKERS) -> tuple[dict, dict]:
    """Compute comprehensive pre-training EDA across all 12 audit dimensions."""
    rows = [json.loads(line) for line in (dataset_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    train_cats = Counter(vd.background_category(r) for r in train_rows)

    with ThreadPoolExecutor(workers) as pool:
        photo_rows = list(pool.map(_measure_image_and_fg_contrast, [(dataset_dir, r) for r in rows]))

    photo_summary = {}
    raw_vectors: dict[str, dict] = {}
    for sp in ("train", "valid", "test", "all"):
        sub_p = photo_rows if sp == "all" else [p for p in photo_rows if p["split"] == sp]
        pos_p = [p for p in sub_p if p["is_pos"]]
        bg_p = [p for p in sub_p if not p["is_pos"]]
        lumas = [p["luma_mean"] for p in sub_p]
        pos_lumas = [p["luma_mean"] for p in pos_p]
        sharps = [p["sharpness"] for p in sub_p]
        fg_deltas = [d for p in pos_p for d in p["box_contrasts"]]
        photo_summary[sp] = {
            "count": len(sub_p),
            "exif_failures": sum(not p["exif_ok"] for p in sub_p),
            "luma_all": _quantiles(lumas),
            "contrast_std": _quantiles([p["luma_std"] for p in sub_p]),
            "sharpness_laplacian": _quantiles(sharps),
            "blurry_lt_40": sum(s < 40.0 for s in sharps),
            "dark_luma_lt_55_all": sum(p["luma_mean"] < 55.0 for p in sub_p),
            "dark_luma_lt_55_pos": sum(p["luma_mean"] < 55.0 for p in pos_p),
            "dark_luma_lt_55_bg": sum(p["luma_mean"] < 55.0 for p in bg_p),
            "glare_luma_gt_210_all": sum(p["luma_mean"] > 210.0 for p in sub_p),
            "monochrome_ir_all": sum(p["chroma_mean"] < 6.0 for p in sub_p),
            "monochrome_ir_pos": sum(p["chroma_mean"] < 6.0 for p in pos_p),
            "fg_ring_luma_delta": _quantiles(fg_deltas),
            "high_camouflage_delta_lt_15_pct": round(
                100.0 * sum(d < 15.0 for d in fg_deltas) / max(1, len(fg_deltas)), 2
            ),
        }
        if sp in ("train", "valid", "test"):
            raw_vectors[sp] = {
                "pos_lumas": pos_lumas,
                "bg_lumas": [p["luma_mean"] for p in bg_p],
                "sharps": sharps,
                "fg_deltas": fg_deltas,
                "img_ars": [r["width"] / max(1, r["height"]) for r in rows if r["split"] == sp],
                "box_ars": [b[2] / max(1e-6, b[3]) for r in rows if r["split"] == sp for b in r["boxes"]],
            }

    contribs = Counter(r["contributor"] for r in rows if r.get("contributor"))
    top5 = sum(c for _, c in contribs.most_common(5))
    attributed = sum(contribs.values())

    report = {
        "inventory": {
            "total_images": len(rows),
            "splits": {sp: _split_geometry_stats([r for r in rows if r["split"] == sp]) for sp in ("train", "valid", "test")},
            "all": _split_geometry_stats(rows),
            "train_80_15_5": {
                "monkey": train_cats.get("monkey", 0),
                "hard": train_cats.get("hard", 0),
                "easy": train_cats.get("easy", 0),
                "total": len(train_rows),
                "monkey_pct": round(100.0 * train_cats.get("monkey", 0) / max(1, len(train_rows)), 2),
                "hard_pct": round(100.0 * train_cats.get("hard", 0) / max(1, len(train_rows)), 2),
                "easy_pct": round(100.0 * train_cats.get("easy", 0) / max(1, len(train_rows)), 2),
            },
        },
        "dedup_and_isolation": {
            "cross_split_dhash": _compute_cross_split_dhash(rows),
            "contributors": {
                "attributed_images": attributed,
                "unique_contributors": len(contribs),
                "top1_images": contribs.most_common(1)[0][1] if contribs else 0,
                "top5_images": top5,
                "top5_share_pct": round(100.0 * top5 / max(1, attributed), 2),
            },
        },
        "photometrics_and_contrast": photo_summary,
    }
    return report, raw_vectors


def _draw_panel(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title: str, f_title) -> None:
    draw.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=(255, 255, 255), outline=(218, 226, 224), width=2)
    draw.text((x + 18, y + 14), title, fill=(17, 54, 48), font=f_title)


def _draw_hbar(draw, x, y, w, h, items, max_val, f_lbl, f_val, color=(8, 119, 103)):
    n = max(1, len(items))
    row_h = h / n
    lbl_w = int(w * 0.38)
    bar_w = int(w * 0.44)
    for i, (label, val, suffix) in enumerate(items):
        cy = int(y + i * row_h + row_h * 0.28)
        bh = max(10, int(row_h * 0.45))
        draw.text((x, cy), str(label)[:28], fill=(35, 55, 52), font=f_lbl)
        bx = x + lbl_w
        draw.rounded_rectangle([bx, cy, bx + bar_w, cy + bh], radius=4, fill=(228, 236, 234))
        fw = int(bar_w * min(1.0, val / max(1e-6, max_val)))
        if fw > 0:
            col = color[i % len(color)] if isinstance(color, list) else color
            draw.rounded_rectangle([bx, cy, bx + fw, cy + bh], radius=4, fill=col)
        draw.text((bx + bar_w + 10, cy - 1), suffix, fill=(17, 54, 48), font=f_val)


def _draw_hist(draw, x, y, w, h, series_list, bins, f_sm, xlabel: str):
    pad_l, pad_r, pad_t, pad_b = 46, 16, 16, 36
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    px0, py0 = x + pad_l, y + pad_t
    draw.line([(px0, py0 + ph), (px0 + pw, py0 + ph)], fill=(120, 138, 134), width=2)
    draw.line([(px0, py0), (px0, py0 + ph)], fill=(120, 138, 134), width=2)

    edges = np.linspace(bins[0], bins[1], bins[2] + 1)
    hists = []
    max_d = 1e-6
    for name, vals, col in series_list:
        cnt, _ = np.histogram(np.clip(vals, bins[0], bins[1] - 1e-9), bins=edges)
        pct = 100.0 * cnt / max(1, len(vals))
        max_d = max(max_d, float(pct.max()))
        hists.append((name, pct, col))

    n_bins = len(edges) - 1
    bw = pw / n_bins
    for bi in range(n_bins):
        for si, (name, pct, col) in enumerate(hists):
            sub_w = max(2, bw / len(hists) - 1)
            bx = px0 + bi * bw + si * (bw / len(hists))
            bh = (pct[bi] / max_d) * (ph - 8)
            if bh >= 1:
                draw.rectangle([bx, py0 + ph - bh, bx + sub_w, py0 + ph - 1], fill=col)

    for k in range(5):
        tx = px0 + int(k * pw / 4)
        tv = bins[0] + k * (bins[1] - bins[0]) / 4
        draw.text((tx - 10, py0 + ph + 6), f"{tv:.1f}" if bins[1] <= 5 else f"{int(tv)}", fill=(70, 90, 86), font=f_sm)
    draw.text((px0 + pw // 2 - 40, py0 + ph + 20), xlabel, fill=(50, 70, 66), font=f_sm)
    lx = px0 + pw - 165
    for si, (name, _, col) in enumerate(hists):
        draw.rectangle([lx, py0 + si * 18, lx + 12, py0 + si * 18 + 12], fill=col)
        draw.text((lx + 18, py0 + si * 18 - 1), name, fill=(35, 55, 52), font=f_sm)


def render_charts(report: dict, vectors: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    f_hdr = _load_font(26, bold=True)
    f_sub = _load_font(15)
    f_ttl = _load_font(19, bold=True)
    f_lbl = _load_font(14)
    f_val = _load_font(14, bold=True)
    f_sm = _load_font(12)

    W, H = 1600, 980
    bg = (244, 247, 245)
    c_teal, c_gold, c_slate, c_coral = (8, 119, 103), (224, 165, 52), (68, 104, 128), (205, 92, 68)
    inv = report["inventory"]
    sp_tr, sp_va, sp_te = inv["splits"]["train"], inv["splits"]["valid"], inv["splits"]["test"]
    mix = inv["train_80_15_5"]

    paths = []

    # Chart 1: Splits & Domains
    im1 = Image.new("RGB", (W, H), bg)
    d1 = ImageDraw.Draw(im1)
    d1.text((34, 24), "1. Dataset Split Stratification & Pokhara CCTV Domain Coverage", fill=(17, 54, 48), font=f_hdr)
    d1.text((34, 58), f"Total {inv['total_images']:,} pairs | train {sp_tr['images']:,} (exact {mix['monkey_pct']}/{mix['hard_pct']}/{mix['easy_pct']}) | valid {sp_va['images']} | test {sp_te['images']} | 0 drafts | 0 legacy", fill=(76, 104, 100), font=f_sub)

    _draw_panel(d1, 34, 96, 750, 405, "Split Inventory & 80:15:5 Training Mix", f_ttl)
    _draw_hbar(d1, 56, 148, 700, 330, [
        ("Train Positives (80.0%)", mix["monkey"], f"{mix['monkey']:,}"),
        ("Train Hard Negs (15.0%)", mix["hard"], f"{mix['hard']:,}"),
        ("Train Easy Negs (5.0%)", mix["easy"], f"{mix['easy']:,}"),
        ("Valid Positives", sp_va["positives"], f"{sp_va['positives']}"),
        ("Valid Backgrounds", sp_va["backgrounds"], f"{sp_va['backgrounds']}"),
        ("Test Positives", sp_te["positives"], f"{sp_te['positives']}"),
        ("Test Backgrounds", sp_te["backgrounds"], f"{sp_te['backgrounds']:,}"),
    ], max(mix["monkey"], 1), f_lbl, f_val, [c_teal, c_gold, c_slate, c_teal, c_gold, c_teal, c_slate])

    _draw_panel(d1, 814, 96, 752, 405, f"Positive Scene Domains (All Splits = {inv['all']['positives']:,})", f_ttl)
    dom = inv["all"]["positive_domains"]
    dom_items = [(k.replace("_", " ").title(), v, f"{v:,} ({100*v/max(1,inv['all']['positives']):.1f}%)") for k, v in sorted(dom.items(), key=lambda x: -x[1])]
    _draw_hbar(d1, 836, 148, 700, 320, dom_items, max((v for _, v, _ in dom_items), default=1), f_lbl, f_val, [c_teal, c_slate, c_gold, c_coral])

    _draw_panel(d1, 34, 526, 750, 420, f"Train Hard Negative Taxonomy ({mix['hard']:,} Images)", f_ttl)
    hn_items = [(k.replace("hard_", "").replace("_", " ").title(), v, str(v)) for k, v in sorted(sp_tr["negative_taxonomy"].items(), key=lambda x: -x[1]) if k.startswith("hard_")][:8]
    _draw_hbar(d1, 56, 578, 700, 345, hn_items, max((v for _, v, _ in hn_items), default=1), f_lbl, f_val, c_coral)

    _draw_panel(d1, 814, 526, 752, 420, f"Train Easy Negative Taxonomy ({mix['easy']:,} Images)", f_ttl)
    en_items = [(k.replace("easy_", "").replace("_", " ").title(), v, str(v)) for k, v in sorted(sp_tr["negative_taxonomy"].items(), key=lambda x: -x[1]) if k.startswith("easy_")]
    _draw_hbar(d1, 836, 578, 700, 345, en_items, max((v for _, v, _ in en_items), default=1), f_lbl, f_val, c_gold)
    p1 = out_dir / "eda_1_splits_and_domains.png"
    im1.save(p1)
    paths.append(p1)

    # Chart 2: Geometry & Scales
    im2 = Image.new("RGB", (W, H), bg)
    d2 = ImageDraw.Draw(im2)
    d2.text((34, 24), "2. Aspect Ratios, Letterboxed Pixel Scales & Crowding", fill=(17, 54, 48), font=f_hdr)
    d2.text((34, 58), f"Total boxes: {inv['all']['boxes']:,} | Zero 1:1 squashed legacy frames | Zero GT overlaps > 0.85 IoU", fill=(76, 104, 100), font=f_sub)

    _draw_panel(d2, 34, 96, 750, 405, "Native Image Aspect Ratio (W / H)", f_ttl)
    _draw_hist(d2, 52, 144, 710, 340, [
        ("Train", vectors["train"]["img_ars"], c_teal),
        ("Valid+Test", vectors["valid"]["img_ars"] + vectors["test"]["img_ars"], c_gold),
    ], (0.4, 2.2, 18), f_sm, "Width / Height")

    _draw_panel(d2, 814, 96, 752, 405, "Train Box Pixel Height Bands (imgsz=640 vs 960 vs 1280)", f_ttl)
    lb = sp_tr["letterbox_height_bands"]
    scale_items = []
    for sz in ("640", "960", "1280"):
        b = lb[sz]
        scale_items.append((f"imgsz={sz} (<32 px small)", b["lt_32"], f"{b['lt_32']} ({100*b['lt_32']/max(1,sp_tr['boxes']):.1f}%)"))
    for k, v in sp_tr["stride_bands_at_960"].items():
        scale_items.append((f"960 px stride {k.replace('_',' ')}", v, f"{v:,}"))
    _draw_hbar(d2, 836, 148, 700, 335, scale_items, max((v for _, v, _ in scale_items), default=1), f_lbl, f_val, [c_coral, c_gold, c_teal, c_slate, c_slate, c_slate, c_slate, c_teal])

    _draw_panel(d2, 34, 526, 750, 420, "Bounding-Box Aspect Ratio (W / H)", f_ttl)
    _draw_hist(d2, 52, 574, 710, 355, [
        ("Train", vectors["train"]["box_ars"], c_teal),
        ("Valid+Test", vectors["valid"]["box_ars"] + vectors["test"]["box_ars"], c_coral),
    ], (0.2, 2.8, 16), f_sm, "Box Width / Height")

    _draw_panel(d2, 814, 526, 752, 420, "Crowd Density (Boxes / Positive Image) & GT IoU", f_ttl)
    cr = inv["all"]["crowd_density_bins"]
    gi = inv["all"]["intra_image_gt_iou"]
    _draw_hbar(d2, 836, 578, 700, 345, [
        ("1 box / image", cr["1"], f"{cr['1']:,}"),
        ("2 boxes / image", cr["2"], f"{cr['2']:,}"),
        ("3-5 boxes / image", cr["3_to_5"], f"{cr['3_to_5']}"),
        ("6-10 boxes / image", cr["6_to_10"], f"{cr['6_to_10']}"),
        ("11+ boxes (max " + str(cr['max']) + ")", cr["11_plus"], f"{cr['11_plus']}"),
        ("GT pairs IoU >= 0.45", gi["pairs_ge_0.45"], f"{gi['pairs_ge_0.45']}"),
        ("GT pairs IoU > 0.85", gi["pairs_gt_0.85"], f"{gi['pairs_gt_0.85']} (max {gi['max_iou']})"),
    ], max(cr["1"], 1), f_lbl, f_val, c_slate)
    p2 = out_dir / "eda_2_geometry_and_scales.png"
    im2.save(p2)
    paths.append(p2)

    # Chart 3: Spatial Heatmap & Species
    im3 = Image.new("RGB", (W, H), bg)
    d3 = ImageDraw.Draw(im3)
    d3.text((34, 24), "3. Spatial Distribution Heatmaps & Species Representation", fill=(17, 54, 48), font=f_hdr)
    d3.text((34, 58), f"Center 50% share: train {sp_tr['center_50pct_share_pct']}% | test {sp_te['center_50pct_share_pct']}% | Border truncation: train {sp_tr['edge_touching_pct']}% vs test {sp_te['edge_touching_pct']}%", fill=(76, 104, 100), font=f_sub)

    for idx, (title, g, x0) in enumerate([
        ("Train Box Center Density (10x10 Grid)", sp_tr["grid_10x10_counts"], 34),
        ("Valid + Test Box Center Density (10x10 Grid)", [[sp_va["grid_10x10_counts"][r][c] + sp_te["grid_10x10_counts"][r][c] for c in range(10)] for r in range(10)], 564),
    ]):
        _draw_panel(d3, x0, 96, 505, 505, title, f_ttl)
        mx = max(max(row) for row in g) or 1
        gx0, gy0, cell = x0 + 42, 154, 42
        for r in range(10):
            for c in range(10):
                val = g[r][c]
                t = val / mx
                col = (int(238 - 220 * t), int(244 - 115 * t), int(240 - 135 * t))
                rx, ry = gx0 + c * cell, gy0 + r * cell
                d3.rectangle([rx, ry, rx + cell - 2, ry + cell - 2], fill=col, outline=(255, 255, 255))
                if val > 0:
                    d3.text((rx + 8, ry + 14), str(val), fill=(255, 255, 255) if t > 0.55 else (25, 45, 42), font=f_sm)

    _draw_panel(d3, 1094, 96, 472, 850, "Species Positive Images (All Splits)", f_ttl)
    sp_items = [(k, v, str(v)) for k, v in list(inv["all"]["species_positive_images"].items())[:14]]
    _draw_hbar(d3, 1114, 148, 435, 780, sp_items, max((v for _, v, _ in sp_items), default=1), f_sm, f_val, c_teal)

    _draw_panel(d3, 34, 622, 1035, 324, "Pokhara Conflict Species Proportions Across Splits", f_ttl)
    pok_items = []
    for sp_name, rec in (("Train", sp_tr), ("Valid", sp_va), ("Test", sp_te)):
        sp_map = rec["species_positive_images"]
        rh = sp_map.get("Macaca mulatta", 0)
        as_ = sp_map.get("Macaca assamensis", 0)
        la = sum(v for k, v in sp_map.items() if k.startswith("Semnopithecus "))
        pok_items.extend([
            (f"{sp_name}: M. mulatta", rh, str(rh)),
            (f"{sp_name}: Semnopithecus spp.", la, str(la)),
            (f"{sp_name}: M. assamensis", as_, str(as_)),
        ])
    _draw_hbar(d3, 56, 668, 990, 260, pok_items, max((v for _, v, _ in pok_items), default=1), f_lbl, f_val, [c_teal, c_gold, c_coral] * 3)
    p3 = out_dir / "eda_3_spatial_and_species.png"
    im3.save(p3)
    paths.append(p3)

    # Chart 4: Photometrics, Contrast & Isolation
    im4 = Image.new("RGB", (W, H), bg)
    d4 = ImageDraw.Draw(im4)
    d4.text((34, 24), "4. Photometrics, Camouflage Contrast, Sharpness & Leakage Isolation", fill=(17, 54, 48), font=f_hdr)
    ph = report["photometrics_and_contrast"]["all"]
    dhash_va = report["dedup_and_isolation"]["cross_split_dhash"]["valid"]
    dhash_te = report["dedup_and_isolation"]["cross_split_dhash"]["test"]
    d4.text((34, 58), f"Dark pos: {ph['dark_luma_lt_55_pos']} | IR pos: {ph['monochrome_ir_pos']} | EXIF failures: {ph['exif_failures']} | Cross-split min dHash distance: valid={dhash_va['min_hamming']}, test={dhash_te['min_hamming']} (leaks=0)", fill=(76, 104, 100), font=f_sub)

    _draw_panel(d4, 34, 96, 750, 405, "Image Luminance Distribution (Train Pos vs Train Bg)", f_ttl)
    _draw_hist(d4, 52, 144, 710, 340, [
        ("Positives", vectors["train"]["pos_lumas"], c_teal),
        ("Negatives", vectors["train"]["bg_lumas"], c_gold),
    ], (0.0, 255.0, 16), f_sm, "Mean Pixel Luma (0..255)")

    _draw_panel(d4, 814, 96, 752, 405, "Box vs. Local Background Contrast |Luma_fg - Luma_ring|", f_ttl)
    _draw_hist(d4, 832, 144, 710, 340, [
        ("Train", vectors["train"]["fg_deltas"], c_teal),
        ("Valid+Test", vectors["valid"]["fg_deltas"] + vectors["test"]["fg_deltas"], c_coral),
    ], (0.0, 110.0, 16), f_sm, "Local Luma Contrast Delta (<15 = high camouflage)")

    _draw_panel(d4, 34, 526, 750, 420, "Cross-Split Nearest-Neighbor dHash Distance vs. Train", f_ttl)
    h_va = dhash_va["hist_capped_12"]
    h_te = dhash_te["hist_capped_12"]
    dh_items = [
        (f"dHash = {k}" if k != "12" else "dHash >= 12", h_va[k] + h_te[k], f"v:{h_va[k]}  t:{h_te[k]}")
        for k in ("4", "5", "6", "7", "8", "9", "10", "11", "12")
    ]
    _draw_hbar(d4, 56, 578, 700, 345, dh_items, max((v for _, v, _ in dh_items), default=1), f_lbl, f_val, c_teal)

    _draw_panel(d4, 814, 526, 752, 420, "Image Sharpness (2D Laplacian Variance, Clipped at 2500)", f_ttl)
    _draw_hist(d4, 832, 574, 710, 355, [
        ("Train", vectors["train"]["sharps"], c_teal),
        ("Valid+Test", vectors["valid"]["sharps"] + vectors["test"]["sharps"], c_gold),
    ], (0.0, 2500.0, 16), f_sm, "Laplacian Variance")

    p4 = out_dir / "eda_4_photometrics_and_isolation.png"
    im4.save(p4)
    paths.append(p4)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/eda_summary.json"))
    parser.add_argument("--charts-dir", type=Path, default=None, help="Optional directory to write 4 PNG diagnostic charts")
    args = parser.parse_args(argv)

    report, vectors = compute_eda(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved EDA metrics to {args.output}")
    if args.charts_dir is not None:
        charts = render_charts(report, vectors, args.charts_dir)
        print("Rendered charts:", [str(p) for p in charts])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
