"""Auto-box field observations with YOLOWorld and render review contact sheets."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

DATA = Path("data")
EXP = DATA / "raw/expansion"
SHEETS = DATA / "cache/expansion_sheets"
RESIZE = Image.Resampling.LANCZOS


def autobox_field_obs() -> list[dict]:
    from ultralytics import YOLOWorld

    meta_path = EXP / "field_obs/field_obs_meta.json"
    rows = json.loads(meta_path.read_bytes())
    weights = Path("models/yolov8s-worldv2.pt")
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLOWorld(str(weights))
    model.set_classes(["monkey"])

    out_path = EXP / "field_obs/auto_boxes.json"
    existing = {}
    if out_path.exists():
        for r in json.loads(out_path.read_bytes()):
            existing[r["id"]] = r

    results = []
    for r in rows:
        img_path = EXP / "field_obs" / r["file"]
        if not img_path.exists():
            continue
        w, h = r.get("width", 0), r.get("height", 0)
        if min(w, h) < 160:
            continue
        if r["id"] in existing and existing[r["id"]].get("boxes"):
            results.append(existing[r["id"]])
            continue
        pred = model.predict(str(img_path), conf=0.15, iou=0.5, agnostic_nms=True, imgsz=640, verbose=False)[0]
        boxes = []
        for b in pred.boxes:
            cx, cy, bw, bh = [round(float(v), 6) for v in b.xywhn[0].tolist()]
            if bw * w >= 6 and bh * h >= 6 and 0 < bw <= 1 and 0 < bh <= 1:
                boxes.append([
                    max(bw / 2, min(1 - bw / 2, cx)),
                    max(bh / 2, min(1 - bh / 2, cy)),
                    bw,
                    bh,
                ])
        if boxes:
            rec = dict(r)
            rec["boxes"] = boxes
            rec["confs"] = [round(float(b.conf.item()), 3) for b in pred.boxes[:len(boxes)]]
            results.append(rec)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"YOLOWorld auto-boxed {len(results)}/{len(rows)} field_obs images", flush=True)
    return results


def render_sheets(prefix: str, items: list[dict], *, tile_w: int = 320, tile_h: int = 240,
                  grid_ticks: bool = False, box_color: str = "#38ffcd", per_sheet: int = 16) -> list[Path]:
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob(f"{prefix}_*.png"):
        old.unlink()
    cols, rows = 4, 4
    pad = 8
    header_h = 26
    cell_w = tile_w + pad
    cell_h = tile_h + header_h + pad
    created = []
    for idx in range(0, len(items), per_sheet):
        batch = items[idx:idx + per_sheet]
        canvas = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (24, 28, 30))
        draw = ImageDraw.Draw(canvas)
        for pos, item in enumerate(batch):
            r_i, c_i = divmod(pos, cols)
            x0 = pad + c_i * cell_w
            y0 = pad + r_i * cell_h
            label_txt = f"{item['id']} | {item.get('tag', '')}"[:42]
            draw.text((x0 + 2, y0 + 4), label_txt, fill=(235, 240, 235))
            img_y = y0 + header_h
            with Image.open(item["img_path"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                iw, ih = im.size
                # Letterbox into tile_w x tile_h so aspect ratio is preserved cleanly
                scale = min(tile_w / iw, tile_h / ih)
                nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
                ox = (tile_w - nw) // 2
                oy = (tile_h - nh) // 2
                resized = im.resize((nw, nh), RESIZE)
                canvas.paste(resized, (x0 + ox, img_y + oy))
            if grid_ticks:
                for gx in (50, 100, 150):
                    tx = x0 + int(gx * tile_w / 200)
                    draw.line([(tx, img_y), (tx, img_y + 5)], fill=(255, 220, 80))
                    draw.line([(tx, img_y + tile_h - 5), (tx, img_y + tile_h)], fill=(255, 220, 80))
                for gy in (50, 100):
                    ty = img_y + int(gy * tile_h / 150)
                    draw.line([(x0, ty), (x0 + 5, ty)], fill=(255, 220, 80))
                    draw.line([(x0 + tile_w - 5, ty), (x0 + tile_w, ty)], fill=(255, 220, 80))
            for cx, cy, bw, bh in item.get("boxes", []):
                bx1 = x0 + ox + (cx - bw / 2) * nw
                by1 = img_y + oy + (cy - bh / 2) * nh
                bx2 = x0 + ox + (cx + bw / 2) * nw
                by2 = img_y + oy + (cy + bh / 2) * nh
                draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=2)
        out_p = SHEETS / f"{prefix}_{idx // per_sheet + 1:02d}.png"
        canvas.save(out_p)
        created.append(out_p)
    print(f"Rendered {len(created)} sheets for {prefix} ({len(items)} items)", flush=True)
    return created


def rescue_assamese_langur() -> list[dict]:
    from ultralytics import YOLOWorld

    rows = json.loads((EXP / "field_obs/field_obs_meta.json").read_bytes())
    out_path = EXP / "field_obs/auto_boxes.json"
    existing = {r["id"]: r for r in json.loads(out_path.read_bytes())}
    targets = [
        r for r in rows
        if r["id"] not in existing and (r["species"] == "Macaca assamensis" or r["species"].startswith("Semnopithecus "))
    ]
    model = YOLOWorld(str(Path("models/yolov8s-worldv2.pt")))
    model.set_classes(["monkey", "macaque", "langur"])
    rescued = []
    for r in targets:
        img_path = EXP / "field_obs" / r["file"]
        w, h = r.get("width", 0), r.get("height", 0)
        if not img_path.exists() or min(w, h) < 160:
            continue
        pred = model.predict(str(img_path), conf=0.08, iou=0.5, agnostic_nms=True, imgsz=640, verbose=False)[0]
        boxes = []
        for b in pred.boxes:
            cx, cy, bw, bh = [round(float(v), 6) for v in b.xywhn[0].tolist()]
            if bw * w >= 6 and bh * h >= 6 and 0 < bw <= 1 and 0 < bh <= 1:
                boxes.append([max(bw / 2, min(1 - bw / 2, cx)), max(bh / 2, min(1 - bh / 2, cy)), bw, bh])
        if boxes:
            rec = dict(r)
            rec["boxes"] = boxes
            rec["confs"] = [round(float(b.conf.item()), 3) for b in pred.boxes[:len(boxes)]]
            rec["pass2"] = True
            existing[r["id"]] = rec
            rescued.append(rec)
    out_path.write_text(json.dumps(list(existing.values()), indent=2), encoding="utf-8")
    print(f"Pass 2 rescued {len(rescued)}/{len(targets)} Assamese/Langur images", flush=True)
    return rescued


def build_all_sheets():
    oid_meta = json.loads((EXP / "openimages/oid_meta.json").read_bytes())
    oid_pos = [
        {"id": r["id"], "img_path": EXP / "openimages" / r["file"], "boxes": r["boxes"], "tag": f"oid {len(r['boxes'])}b"}
        for r in oid_meta if r["kind"] == "oid_pos"
    ]
    render_sheets("oid_pos", oid_pos, box_color="#38ffcd")

    oid_neg = [
        {"id": r["id"], "img_path": EXP / "openimages" / r["file"], "boxes": [], "tag": r["context"]}
        for r in oid_meta if r["kind"] == "oid_neg"
    ]
    render_sheets("oid_neg_sample", oid_neg[::5], box_color="#ff6b6b")

    k_meta = json.loads((EXP / "kyoto_oid/kyoto_oid_meta.json").read_bytes())
    k_items = [
        {"id": r["id"], "img_path": EXP / "kyoto_oid" / r["file"], "boxes": r["boxes"],
         "tag": ("KW " if r.get("kw_hit") else "") + f"{len(r['boxes'])}b"}
        for r in k_meta
    ]
    render_sheets("kyoto_oid", k_items, box_color="#38ffcd")

    fo_meta = json.loads((EXP / "field_obs/auto_boxes.json").read_bytes())
    for label, pred_fn in [
        ("field_obs_assamese", lambda s: s == "Macaca assamensis"),
        ("field_obs_langur", lambda s: s.startswith("Semnopithecus ")),
        ("field_obs_rhesus", lambda s: s == "Macaca mulatta"),
    ]:
        sub = [
            {"id": r["id"], "img_path": EXP / "field_obs" / r["file"], "boxes": r["boxes"],
             "tag": f"{r['species'].split()[1][:6]} {r['context']}"}
            for r in fo_meta if pred_fn(r["species"])
        ]
        render_sheets(label, sub, grid_ticks=True, box_color="#ffdb50")

    wcs_meta = json.loads((EXP / "wcs_more/wcs_more_meta.json").read_bytes())
    wcs_pos = [
        {"id": "wcs_" + r["id"][:10], "img_path": EXP / "wcs_more" / r["file"], "boxes": r["boxes"], "tag": r["species"]}
        for r in wcs_meta if r["boxes"]
    ]
    render_sheets("wcs_pos", wcs_pos, box_color="#38ffcd")
    wcs_neg = [
        {"id": "wcs_" + r["id"][:10], "img_path": EXP / "wcs_more" / r["file"], "boxes": [], "tag": r["species"]}
        for r in wcs_meta if not r["boxes"]
    ]
    render_sheets("wcs_neg_sample", wcs_neg[::2], box_color="#ff6b6b")

    af_meta = json.loads((EXP / "agrifield_more/agrifield_meta.json").read_bytes())
    af_items = [
        {"id": r["id"], "img_path": EXP / "agrifield_more" / r["file"], "boxes": [], "tag": "agrifield"}
        for r in af_meta[::4]
    ]
    render_sheets("agrifield_sample", af_items, box_color="#ff6b6b")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheets-only", action="store_true")
    parser.add_argument("--rescue", action="store_true")
    args = parser.parse_args()
    if args.rescue:
        rescued = rescue_assamese_langur()
        res_items = [
            {"id": r["id"], "img_path": EXP / "field_obs" / r["file"], "boxes": r["boxes"],
             "tag": f"{r['species'].split()[1][:6]} {r['context']}"}
            for r in rescued
        ]
        render_sheets("field_obs_rescued", res_items, grid_ticks=True, box_color="#ffdb50")
        oid_meta = json.loads((EXP / "openimages/oid_meta.json").read_bytes())
        oid_dist = [
            {"id": r["id"], "img_path": EXP / "openimages" / r["file"], "boxes": [], "tag": r["context"]}
            for r in oid_meta if r["kind"] == "oid_neg" and r["context"].startswith("distractor_")
        ]
        render_sheets("oid_distractor_all", oid_dist, box_color="#ff6b6b")
        return
    if not args.sheets_only:
        autobox_field_obs()
    build_all_sheets()


if __name__ == "__main__":
    main()
