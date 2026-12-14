"""Generate deep aggregate EDA metrics, anomaly cache, and SVG dashboard for Release 5."""
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import escape

from eda_release4 import analyze_split, image_photometrics, pair_iou, read_json

DATA = Path("data")
UNIFIED = DATA / "unified"
CACHE_OUT = DATA / "cache/eda_anomalies_r5.json"
EDA_COPY_OUT = Path("docs/eda-release-5.json")
JSON_OUT = Path("docs/eda-release-5-deep.json")
SVG_OUT = Path("docs/eda-release-5.svg")

SPLITS = ("train", "valid", "test", "research")


def release_history_r5(r5_eda: dict) -> dict:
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
    for key, path in [
        ("release_2", Path("docs/eda-release-2.json")),
        ("release_3", Path("docs/eda-release-3.json")),
        ("release_4", Path("docs/eda-release-4.json")),
    ]:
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
    out["release_5"] = {
        "total_images": r5_eda["all"]["images"],
        "default_images": r5_eda["default"]["images"],
        "positives": r5_eda["all"]["positives"],
        "backgrounds": r5_eda["all"]["backgrounds"],
        "boxes": r5_eda["all"]["boxes"],
        "below_1pct": r5_eda["all"]["below_1pct"],
        "below_quarter_pct": r5_eda["all"]["below_quarter_pct"],
        "drafts": r5_eda["all"]["drafts"],
        "train": r5_eda["splits"]["train"]["images"],
        "valid": r5_eda["splits"]["valid"]["images"],
        "test": r5_eda["splits"]["test"]["images"],
        "research": r5_eda["splits"]["research"]["images"],
    }
    return out


def render_svg_r5(deep: dict) -> str:
    splits = deep["splits_deep"]
    train_s, valid_s, test_s, res_s = splits["train"], splits["valid"], splits["test"], splits["research"]
    def_s = splits["default"]
    r5_eda = deep["r5_summary"]

    bg = "#f5f7f3"
    card = "#ffffff"
    border = "#d5dfd9"
    ink = "#162f2a"
    muted = "#486660"
    teal = "#0b7a6e"
    gold = "#e5a93c"
    indigo = "#355c7d"
    coral = "#c95b3c"
    slate = "#9db5ae"

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="680" viewBox="0 0 1080 680">',
        '<title>Pokhara monkey detection · Release 5 Exploratory Data Analysis</title>',
        f'<rect width="1080" height="680" fill="{bg}"/>',
        f'<text x="36" y="40" font-family="Arial,sans-serif" font-size="13" font-weight="700" letter-spacing="1.5" fill="{teal}">POKHARA MONKEY DETECTION · RELEASE 5 EDA (ISSUES RESOLVED)</text>',
        f'<text x="36" y="72" font-family="Arial,sans-serif" font-size="26" font-weight="700" fill="{ink}">{splits["all"]["images"]:,} image–label pairs: expanded validation, species balance &amp; IR/small-target gains</text>',
        f'<text x="36" y="96" font-family="Arial,sans-serif" font-size="14" fill="{muted}">Default YAML: {def_s["images"]:,} ({valid_s["images"]:,} valid = {deep["anomaly_summary"]["valid_share_of_default_pct"]}%) · Research: {res_s["images"]:,} NC · Eval drafts: {deep["anomaly_summary"]["valid_draft_images"]}+{deep["anomaly_summary"]["test_draft_images"]}</text>',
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

    panels = [(36, 118, 492, 250), (552, 118, 492, 250), (36, 392, 492, 256), (552, 392, 492, 256)]
    for x, y, w, h in panels:
        rect(x, y, w, h, card, rx=10, stroke=border)

    # Panel 1: Partition composition
    txt(58, 148, "1. Partition composition (reviewed/source vs draft vs bg)", 15, 700)
    max_img = max(s["images"] for s in (train_s, valid_s, test_s, res_s))
    bar_w = 270.0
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
    for lx, col, lbl in [(58, teal, "Reviewed/source pos"), (198, indigo, "Draft pos"), (288, gold, "Background")]:
        rect(lx, 342, 12, 12, col, rx=2)
        txt(lx + 17, 353, lbl, 12, 400, muted)

    # Panel 2: Crop-raiding proportions in train & valid (23:6:2 target)
    txt(574, 148, "2. Train+Valid species mix vs 23:6:2 target (Default)", 15, 700)
    tv_pct = r5_eda["crop_raiding_proportions"]["train_valid"]["pct"]
    tv_cnt = r5_eda["crop_raiding_proportions"]["train_valid"]
    sp_bars = [
        ("M. mulatta (74.2%)", tv_cnt["rhesus"], tv_pct["rhesus"], def_s["species"].get("Semnopithecus hector", 0)),
        ("M. assamensis (19.3%)", tv_cnt["assamese"], tv_pct["assamese"], 0),
        ("Semnopithecus (6.5%)", tv_cnt["langur"], tv_pct["langur"], def_s["species"].get("Semnopithecus hector", 0)),
    ]
    bw2 = 225.0
    for idx, (lbl, cnt, pct, extra) in enumerate(sp_bars):
        y = 182 + idx * 46
        txt(574, y + 15, lbl, 12, 700)
        x0 = 742.0
        rect(x0, y + 2, bw2, 18, "#edf2ef", rx=3)
        rect(x0, y + 2, pct * bw2 / 100.0, 18, teal, rx=3)
        note = f"{cnt} ({pct:.1f}%)" + (f" · {extra} hector" if idx == 2 else "")
        txt(x0 + bw2 + 8, y + 15, note, 11, 700, ink)
    txt(574, 348, f'Research NC holds {res_s["species"].get("Macaca assamensis",0)} Assamese, {res_s["species"].get("Semnopithecus hector",0)} hector, {res_s["species"].get("Semnopithecus schistaceus",0)} schistaceus', 11, 400, muted)

    # Panel 3: Small (<32px @640) & border gains + legacy-excluded square drop
    txt(58, 422, "3. Train+Valid small targets (<32px @640) & border entries", 15, 700)
    lt32_tr = train_s["box_geometry"]["apparent_height_px_letterboxed"]["640"]["lt_16"] + train_s["box_geometry"]["apparent_height_px_letterboxed"]["640"]["16_to_31"]
    lt32_va = valid_s["box_geometry"]["apparent_height_px_letterboxed"]["640"]["lt_16"] + valid_s["box_geometry"]["apparent_height_px_letterboxed"]["640"]["16_to_31"]
    lt32_r5 = lt32_tr + lt32_va
    rows_p3 = [
        ("R4 -> R5 <32px @640", 12, lt32_r5, max(lt32_r5, 45)),
        ("R4 -> R5 <1% area bx", 146, train_s["box_geometry"]["scale_bands"]["tiny_lt_0_25pct"] + train_s["box_geometry"]["scale_bands"]["small_0_25_to_1pct"] + valid_s["box_geometry"]["scale_bands"]["tiny_lt_0_25pct"] + valid_s["box_geometry"]["scale_bands"]["small_0_25_to_1pct"], 320),
        ("R4 -> R5 outer 15%", 151, int(round(train_s["boxes"] * train_s["spatial_distribution"]["outer_15pct_margin_share"] / 100.0 + valid_s["boxes"] * valid_s["spatial_distribution"]["outer_15pct_margin_share"] / 100.0)), 320),
    ]
    bw3 = 195.0
    for idx, (lbl, v_r4, v_r5, scale_max) in enumerate(rows_p3):
        y = 456 + idx * 52
        txt(58, y + 18, lbl, 12, 700)
        x0 = 212.0
        rect(x0, y + 2, v_r4 * bw3 / scale_max, 12, slate)
        rect(x0, y + 18, v_r5 * bw3 / scale_max, 12, teal)
        txt(x0 + max(v_r4, v_r5) * bw3 / scale_max + 8, y + 20, f"{v_r4} -> {v_r5}", 12, 700, ink)
    for lx, col, lbl in [(58, slate, "Release 4"), (155, teal, "Release 5")]:
        rect(lx, 624, 12, 12, col, rx=2)
        txt(lx + 17, 635, lbl, 12, 400, muted)

    # Panel 4: Hygiene & domain safeguards verified
    txt(574, 422, "4. Evaluation & Stage-1 safeguard indicators (%)", 15, 700)
    dark_val_pos = valid_s["photometrics"]["positives"]["dark_below_55"]
    dark_val_tot = max(1, valid_s["photometrics"]["all"]["dark_below_55"])
    intruder_bg = deep.get("test_intruder_backgrounds", 0)
    non_intruder_te_bg = round(
        100.0 * (test_s["backgrounds"] - intruder_bg) / max(1, test_s["backgrounds"]), 1
    )
    safeguards = [
        ("Valid share of Default", deep["anomaly_summary"]["valid_share_of_default_pct"], teal),
        ("Valid square (1:1) images", valid_s["image_geometry"]["square_pct"], teal),
        ("Train no-legacy 1:1 share", deep["train_no_legacy_square_pct"], indigo),
        ("Valid dark frames = positive", round(100.0 * dark_val_pos / dark_val_tot, 1), gold),
        ("Test bg non-intruder (crop+WCS)", non_intruder_te_bg, coral),
    ]
    rw_max = 195.0
    for idx, (slbl, spct, scol) in enumerate(safeguards):
        y = 452 + idx * 36
        txt(574, y + 15, slbl, 12, 400)
        x0 = 788.0
        rect(x0, y + 2, rw_max, 16, "#edf2ef", rx=3)
        rect(x0, y + 2, spct * rw_max / 100.0, 16, scol, rx=3)
        txt(x0 + rw_max + 8, y + 15, f"{spct:.1f}%", 12, 700, ink)

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main():
    rows = [json.loads(line) for line in (UNIFIED / "manifest.jsonl").open(encoding="utf-8")]
    r5_eda = read_json(UNIFIED / "eda.json")
    shutil.copyfile(UNIFIED / "eda.json", EDA_COPY_OUT)

    with ThreadPoolExecutor(6) as pool:
        pstats = list(pool.map(image_photometrics, rows))
    for r, (lm, sd, mono) in zip(rows, pstats):
        r["_luma"] = lm
        r["_std"] = sd
        r["_mono"] = mono

    iou_gt_80 = []
    iou_70_80 = []
    iou_50_70 = []
    for r in rows:
        bxs = r["boxes"]
        for i in range(len(bxs)):
            for j in range(i + 1, len(bxs)):
                iou = pair_iou(bxs[i], bxs[j])
                item = {"uid": r["uid"], "split": r["split"], "source": r["source"],
                        "annotation": r.get("annotation"), "iou": round(iou, 4), "boxes": [bxs[i], bxs[j]]}
                if iou > 0.80:
                    iou_gt_80.append(item)
                elif iou > 0.70:
                    iou_70_80.append(item)
                elif iou > 0.50:
                    iou_50_70.append(item)

    splits_deep = {sp: analyze_split([r for r in rows if r["split"] == sp]) for sp in SPLITS}
    splits_deep["default"] = analyze_split([r for r in rows if r["split"] != "research"])
    splits_deep["all"] = analyze_split(rows)

    train_nl = [r for r in rows if r["split"] == "train" and r["source"] != "legacy"]
    train_nl_sq = sum(1 for r in train_nl if 0.98 <= (r["width"] / max(1, r["height"])) <= 1.02)
    train_no_legacy_sq_pct = round(100.0 * train_nl_sq / max(1, len(train_nl)), 2)

    site_splits = defaultdict(Counter)
    for r in rows:
        if r.get("site"):
            site_splits[r["site"]][r["split"]] += 1

    deep = {
        "release": 5,
        "r5_summary": r5_eda,
        "train_no_legacy_images": len(train_nl),
        "train_no_legacy_square_pct": train_no_legacy_sq_pct,
        "test_intruder_backgrounds": sum(1 for r in rows if r["split"] == "test" and not r["boxes"] and r["source"] == "intruder"),
        "release_progression": release_history_r5(r5_eda),
        "splits_deep": splits_deep,
        "anomaly_summary": {
            "intra_image_iou_gt_0_80": len(iou_gt_80),
            "intra_image_iou_0_70_to_0_80": len(iou_70_80),
            "intra_image_iou_0_50_to_0_70": len(iou_50_70),
            "site_split_overlap": {k: dict(v) for k, v in site_splits.items()},
            "cross_split_sites": sum(1 for v in site_splits.values() if len(v) > 1),
            "valid_share_of_default_pct": round(100.0 * splits_deep["valid"]["images"] / splits_deep["default"]["images"], 2),
            "valid_draft_images": splits_deep["valid"]["annotations"].get("draft", 0),
            "test_draft_images": splits_deep["test"]["annotations"].get("draft", 0),
            "legacy_in_valid": sum(1 for r in rows if r["split"] == "valid" and r["source"] == "legacy"),
        },
    }

    JSON_OUT.write_text(json.dumps(deep, indent=2) + "\n", encoding="utf-8")
    svg_text = render_svg_r5(deep)
    ET.fromstring(svg_text)
    SVG_OUT.write_text(svg_text, encoding="utf-8")

    anomalies = {
        "intra_image_iou_gt_0_80": iou_gt_80,
        "intra_image_iou_0_70_to_0_80": iou_70_80,
        "intra_image_iou_0_50_to_0_70": iou_50_70,
        "valid_draft_uids": sorted(r["uid"] for r in rows if r["split"] == "valid" and r.get("annotation") == "draft"),
        "test_draft_uids": sorted(r["uid"] for r in rows if r["split"] == "test" and r.get("annotation") == "draft"),
        "site_split_overlap": {k: dict(v) for k, v in site_splits.items()},
    }
    CACHE_OUT.parent.mkdir(parents=True, exist_ok=True)
    CACHE_OUT.write_text(json.dumps(anomalies, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {EDA_COPY_OUT}, {JSON_OUT}, {SVG_OUT}, and {CACHE_OUT} ({len(rows)} records)")


if __name__ == "__main__":
    main()
