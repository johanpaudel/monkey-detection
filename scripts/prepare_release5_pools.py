"""Prepare open-licensed Release 5 supplements and render visual review sheets."""
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unify  # noqa: E402
from field_review import catalog as fc_catalog  # noqa: E402

DATA = Path("data")
EXP = DATA / "raw/expansion"
WCS_OUT = EXP / "wcs_r5"
ASSAM_OUT = EXP / "assamese_r5"
SHEETS = DATA / "cache/r5_sheets"
WCS_BASE_URL = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/"
UA = "PokharaMonkeyDatasetAudit/1.0 (municipal research)"
RESIZE = Image.Resampling.LANCZOS


def http_get(url: str, timeout: int = 45) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": UA}), timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed {url}")


def render_grid_sheets(
    prefix: str,
    items: list[dict],
    *,
    cols: int = 4,
    rows: int = 4,
    tile_w: int = 340,
    tile_h: int = 255,
    box_color: str = "#ffdb50",
) -> list[Path]:
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob(f"{prefix}_*.jpg"):
        old.unlink()
    per_sheet = cols * rows
    pad = 8
    header_h = 26
    cell_w = tile_w + pad
    cell_h = tile_h + header_h + pad
    created = []
    for idx in range(0, len(items), per_sheet):
        batch = items[idx : idx + per_sheet]
        canvas = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (22, 26, 28))
        draw = ImageDraw.Draw(canvas)
        for pos, item in enumerate(batch):
            r_i, c_i = divmod(pos, cols)
            x0 = pad + c_i * cell_w
            y0 = pad + r_i * cell_h
            label = f"{item['uid']} | {item.get('tag', '')}"[:46]
            draw.text((x0 + 2, y0 + 5), label, fill=(240, 244, 240))
            img_y = y0 + header_h
            with Image.open(item["img_path"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                iw, ih = im.size
                scale = min(tile_w / iw, tile_h / ih)
                nw = max(1, int(round(iw * scale)))
                nh = max(1, int(round(ih * scale)))
                ox = (tile_w - nw) // 2
                oy = (tile_h - nh) // 2
                canvas.paste(im.resize((nw, nh), RESIZE), (x0 + ox, img_y + oy))
            for b in item.get("boxes", []):
                cx, cy, bw, bh = b[:4]
                bx1 = x0 + ox + (cx - bw / 2) * nw
                by1 = img_y + oy + (cy - bh / 2) * nh
                bx2 = x0 + ox + (cx + bw / 2) * nw
                by2 = img_y + oy + (cy + bh / 2) * nh
                draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=2)
        out_p = SHEETS / f"{prefix}_{idx // per_sheet + 1:02d}.jpg"
        canvas.save(out_p, quality=90)
        created.append(out_p)
    return created


def prepare_wcs_pool(manifest_rows: list[dict], target_cap: int = 130) -> list[dict]:
    WCS_OUT.mkdir(parents=True, exist_ok=True)
    (WCS_OUT / "images").mkdir(parents=True, exist_ok=True)
    in_r4_wcs_ids = {r["key"] for r in manifest_rows if r["source"] == "WCS"}
    in_r4_wcs_locs = {r["group"] for r in manifest_rows if r["source"] == "WCS"}

    with zipfile.ZipFile(DATA / "raw/indexes/wcs.zip") as zf:
        d = json.loads(zf.read(zf.namelist()[0]))
    cats = {c["id"]: c["name"].lower() for c in d["categories"]}
    macaca_cids = {cid for cid, name in cats.items() if name.startswith("macaca ")}
    ann = defaultdict(list)
    for a in d["annotations"]:
        ann[a["image_id"]].append(a)

    # Local fallback cache of already-downloaded WCS JPEGs if network hiccups
    local_wcs_map = {}
    for root in (DATA / "raw/conservation/wcs", DATA / "research/wcs", EXP / "wcs_more"):
        if root.exists():
            for p in root.rglob("*.jpg"):
                local_wcs_map.setdefault(p.stem, p)

    candidates = []
    for im in d["images"]:
        if im["id"] in in_r4_wcs_ids or im.get("corrupt") or not im["file_name"].startswith("animals/"):
            continue
        loc = "wcs:" + str(im["location"])
        if loc in in_r4_wcs_locs:
            continue
        bs = ann[im["id"]]
        if not bs or not all(a.get("bbox") and not a.get("sequence_level_annotation") for a in bs):
            continue
        names = {cats[a["category_id"]] for a in bs}
        if not ({a["category_id"] for a in bs} <= macaca_cids):
            continue

        w, h = float(im["width"]), float(im["height"])
        scale640 = 640.0 / max(w, h)
        yolo_boxes = []
        valid_geom = True
        for b in bs:
            x, y, bw, bh = b["bbox"]
            cx, cy, nbw, nbh = (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h
            if not (0 < nbw <= 1 and 0 < nbh <= 1 and nbw / 2 - 1e-6 <= cx <= 1 - nbw / 2 + 1e-6 and nbh / 2 - 1e-6 <= cy <= 1 - nbh / 2 + 1e-6):
                valid_geom = False
                break
            yolo_boxes.append([round(min(1 - nbw / 2, max(nbw / 2, cx)), 9),
                               round(min(1 - nbh / 2, max(nbh / 2, cy)), 9),
                               round(min(1.0, nbw), 9),
                               round(min(1.0, nbh), 9)])
        if not valid_geom:
            continue

        is_lt32 = any(b["bbox"][3] * scale640 < 32.0 for b in bs)
        is_lt1pct = any((b["bbox"][2] * b["bbox"][3]) / (w * h) < 0.01 for b in bs)
        is_border = any(cx < 0.15 or cx > 0.85 or cy < 0.15 or cy > 0.85 for cx, cy, _, _ in yolo_boxes)
        dt = im.get("datetime")
        dt = dt if isinstance(dt, str) else ""
        hour = int(dt[11:13]) if len(dt) >= 13 and dt[11:13].isdigit() else 12
        is_night = hour < 6 or hour >= 18
        if not (is_lt32 or is_lt1pct or is_border or is_night):
            continue

        tags = []
        if is_night:
            tags.append("night_ir")
        if is_lt32:
            tags.append("lt32")
        elif is_lt1pct:
            tags.append("lt1pct")
        if is_border:
            tags.append("border")
        is_target_sp = bool(names & {"macaca assamensis", "macaca mulatta"})
        # Prioritize night_ir, <32px, target species (assamensis/mulatta), <1%, border
        priority = (
            not is_night,
            not is_lt32,
            not is_target_sp,
            not is_lt1pct,
            not is_border,
            im["location"],
            im["id"],
        )
        candidates.append((priority, im, yolo_boxes, names, tags))

    candidates.sort(key=lambda x: x[0])
    picked = []
    seq_counts = Counter()
    for _, im, yolo_boxes, names, tags in candidates:
        if "night_ir" not in tags and len(picked) >= target_cap:
            continue
        if seq_counts[im["seq_id"]] >= 2:
            continue
        seq_counts[im["seq_id"]] += 1
        picked.append((im, yolo_boxes, names, tags))

    def fetch_one(item):
        im_row, yolo_boxes, names, tags = item
        dest = WCS_OUT / "images" / f"{im_row['id']}.jpg"
        w, h = im_row["width"], im_row["height"]
        if not dest.exists():
            src_local = local_wcs_map.get(im_row["id"])
            try:
                raw = src_local.read_bytes() if src_local else http_get(WCS_BASE_URL + im_row["file_name"], timeout=45)
                with Image.open(io.BytesIO(raw)) as pil:
                    pil.load()
                    if pil.getexif().get(274, 1) != 1:
                        pil = ImageOps.exif_transpose(pil).convert("RGB")
                        if pil.size != (w, h):
                            return None
                        pil.save(dest, quality=94)
                    else:
                        if pil.size != (w, h):
                            return None
                        dest.write_bytes(raw)
            except Exception as exc:
                print("WCS skip:", im_row["id"], str(exc)[:60], flush=True)
                return None
        return {
            "id": im_row["id"],
            "file": dest.relative_to(WCS_OUT).as_posix(),
            "width": w,
            "height": h,
            "country": im_row.get("country_code", ""),
            "location": im_row["location"],
            "sequence": im_row["seq_id"],
            "timestamp": str(im_row.get("datetime") or ""),
            "species": "+".join(sorted(n.capitalize() for n in names)),
            "tags": tags,
            "context": "night_macaca_r5" if "night_ir" in tags else "small_border_r5",
            "boxes": unify.dedup_boxes(yolo_boxes, 0.85),
            "reference": WCS_BASE_URL + im_row["file_name"],
        }

    print(f"Preparing {len(picked)} location-disjoint WCS Macaca frames...", flush=True)
    with ThreadPoolExecutor(5) as pool:
        kept = [r for r in pool.map(fetch_one, picked) if r is not None]
    (WCS_OUT / "wcs_r5_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    print(f"WCS R5 pool ready: {len(kept)} frames across {len({r['location'] for r in kept})} locations; tags={Counter(t for r in kept for t in r['tags'])}", flush=True)
    return kept


def prepare_assamese_pool(manifest_rows: list[dict]) -> list[dict]:
    from ultralytics import YOLOWorld

    ASSAM_OUT.mkdir(parents=True, exist_ok=True)
    (ASSAM_OUT / "images").mkdir(parents=True, exist_ok=True)
    in_r4_uids = {r["uid"] for r in manifest_rows}
    fc_rev = unify.read(DATA / "raw/field_collection/reviewed.json")
    fc_cat = fc_catalog()
    nepal_dir = DATA / "raw/conservation/nepal"
    nepal_cred = unify.read(nepal_dir / "credits.json")

    raw_items = []
    for k, v in sorted(nepal_cred.items()):
        if "nc" in v.get("license", "").lower() or v.get("species") != "Macaca assamensis":
            continue
        if f"photo_{k}" in in_r4_uids or f"field4_{k}" in in_r4_uids:
            continue
        src = nepal_dir / v["file"]
        if src.exists():
            raw_items.append({
                "id": f"npl_{k}",
                "key": str(k),
                "src": src,
                "species": "Macaca assamensis",
                "license": v["license"],
                "source": "observation",
                "region": v.get("region", "Nepal conservation"),
                "reference": v["source"],
                "credit": v["credit"],
                "observed": v.get("observed"),
                "group": f"obs_assam:{k}",
                "contributor": unify.contributor_hash(v["credit"], k),
            })

    for k, m in sorted(fc_cat.items()):
        if k in fc_rev or "nc" in m.get("license", "").lower() or m.get("species") != "Macaca assamensis":
            continue
        src = DATA / "raw/field_collection/images" / f"{k}.jpg"
        if src.exists():
            raw_items.append({
                "id": f"fc_{k}",
                "key": k,
                "src": src,
                "species": "Macaca assamensis",
                "license": m["license"],
                "source": m["source"],
                "region": m.get("region", "Range-wide"),
                "reference": m["reference"],
                "credit": m["credit"],
                "observed": m.get("observed"),
                "group": m["group"],
                "contributor": unify.contributor_hash(m["credit"], m.get("account") or m["group"]),
            })

    model = YOLOWorld("models/yolov8s-worldv2.pt")
    model.set_classes(["monkey", "macaque", "langur"])
    kept = []
    for item in raw_items:
        dest = ASSAM_OUT / "images" / f"{item['id']}.jpg"
        with Image.open(item["src"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1600, 1600), RESIZE)
            w, h = im.size
            if min(w, h) < 160:
                continue
            im.save(dest, quality=94)
        pred = model.predict(str(dest), conf=0.10, iou=0.45, agnostic_nms=True, imgsz=736, verbose=False)[0]
        boxes = []
        for b in pred.boxes:
            cx, cy, bw, bh = [round(float(v), 6) for v in b.xywhn[0].tolist()]
            if bw * w >= 5 and bh * h >= 5 and 0 < bw <= 1 and 0 < bh <= 1:
                boxes.append([
                    round(max(bw / 2, min(1 - bw / 2, cx)), 6),
                    round(max(bh / 2, min(1 - bh / 2, cy)), 6),
                    round(min(1.0, bw), 6),
                    round(min(1.0, bh), 6),
                ])
        rec = {k: v for k, v in item.items() if k != "src"}
        rec["file"] = dest.relative_to(ASSAM_OUT).as_posix()
        rec["width"] = w
        rec["height"] = h
        rec["boxes"] = unify.dedup_boxes(boxes, 0.85) if boxes else []
        rec["method"] = "YOLOWorld proposal" if rec["boxes"] else "unboxed"
        kept.append(rec)

    (ASSAM_OUT / "assamese_r5_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    print(f"Assamese R5 pool ready: {len(kept)} images ({sum(bool(r['boxes']) for r in kept)} with proposals)", flush=True)
    return kept


def main():
    manifest_rows = list(unify.records(DATA / "unified/manifest.jsonl"))
    wcs_rows = prepare_wcs_pool(manifest_rows)
    assam_rows = prepare_assamese_pool(manifest_rows)

    wcs_sheet_items = [
        {"uid": f"wcs_{r['id']}", "img_path": WCS_OUT / r["file"], "boxes": r["boxes"], "tag": ",".join(r["tags"])}
        for r in wcs_rows
    ]
    render_grid_sheets("wcs_r5", wcs_sheet_items, box_color="#38ffcd")

    assam_sheet_items = [
        {"uid": r["id"], "img_path": ASSAM_OUT / r["file"], "boxes": r["boxes"], "tag": f"{len(r['boxes'])}b {r['method']}"}
        for r in assam_rows
    ]
    render_grid_sheets("assamese_r5", assam_sheet_items, box_color="#ffdb50")
    print("Sheets rendered under", SHEETS, flush=True)


if __name__ == "__main__":
    main()
