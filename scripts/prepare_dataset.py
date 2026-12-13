"""Prepare YOLO data locally. No network access and no changes to source files."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageStat
from fetch_sources import DATA, index, member

WORK = DATA.parent / "cache" / "screened"
OUT = DATA / "release-1"
LEGACY = DATA / "legacy"
RESIZE = Image.Resampling.LANCZOS


def dhash(im):
    a = np.asarray(im.resize((9, 8), RESIZE))
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


def screen(source, key, payload, boxes, label="", dims=None):
    item = dict(source=source, key=key, label=label, status="eligible")
    try:
        with Image.open(io.BytesIO(payload)) as img:
            w, h = img.size
            item.update(width=w, height=h)
            if dims and dims != (w, h):
                item.update(status="dimensions")
                return item
            if img.getexif().get(274, 1) != 1 and boxes:
                item.update(status="orientation")
                return item
            img = ImageOps.exif_transpose(img).convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError):
        item.update(status="decode")
        return item
    w, h = img.size
    item.update(width=w, height=h, sha256=hashlib.sha256(payload).hexdigest())
    if boxes is None:
        item.update(status="label_error")
        return item
    for x, y, bw, bh in boxes:
        if not (bw*w >= 3 and bh*h >= 3 and x-bw/2 >= -1e-6 and y-bh/2 >= -1e-6
                and x+bw/2 <= 1.000001 and y+bh/2 <= 1.000001):
            item.update(status="invalid_box")
            return item
    item["boxes"] = boxes
    gray = img.convert("L").resize((96, 96), RESIZE)
    stats = ImageStat.Stat(gray)
    item.update(light=round(stats.mean[0], 1), contrast=round(stats.stddev[0], 1),
                normal=dhash(gray), mirror=dhash(ImageOps.mirror(gray)))
    corners = np.asarray(gray)[np.ix_([0, 1, 2, 93, 94, 95], [0, 1, 2, 93, 94, 95])]
    if min(w, h) < (300 if source == "legacy" else 140):
        item["status"] = "low_resolution"
    elif source == "legacy" and (corners < 12).mean() > .85:
        item["status"] = "dark_corners"
    elif stats.stddev[0] < 10:
        item["status"] = "low_contrast"
    elif source == "legacy" and any(bw*bh > .65 for x, y, bw, bh in boxes):
        item["status"] = "extreme_closeup"
    else:
        uid = source + "_" + hashlib.sha256(key.encode()).hexdigest()[:16]
        item["uid"] = uid
        img.thumbnail((1600, 1600), RESIZE)
        img.save(WORK / (uid + ".jpg"), quality=94)
    return item


def legacy():
    for split in ["train", "valid", "test"]:
        for path in sorted((LEGACY / split / "images").glob("*.jpg")):
            txt = LEGACY / split / "labels" / (path.stem + ".txt")
            rows = [line.split() for line in txt.read_text().splitlines() if line.strip()]
            boxes = [list(map(float, row[1:])) for row in rows] if rows and all(
                len(row) == 5 and row[0] == "0" for row in rows) else None
            yield screen("legacy", path.relative_to(LEGACY).as_posix(), path.read_bytes(), boxes)


def kyoto_item(record):
    key, _, masks = record
    raw = (DATA / "kyoto" / key).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
    boxes = []
    for individual in json.loads(masks):
        pts = [p for segment in individual for p in segment["segment"]]
        if not pts:
            boxes = []
            break
        xs, ys = zip(*pts)
        boxes.append(rect(min(xs), min(ys), max(xs), max(ys), w, h))
    return screen(key[:4], key, raw, boxes or None, "rhesus")


def kyoto():
    root = DATA / "kyoto"
    with (root / "annotations.csv").open(encoding="utf8", newline="") as fh:
        names = {p.name for p in root.glob("Zoo[CD]_*.jpg")}
        records = [r for r in csv.reader(fh) if r[0] in names]
    with ThreadPoolExecutor(4) as pool:
        yield from pool.map(kyoto_item, records)


def rect(l, t, r, b, w, h):
    return [(l+r)/(2*w), (t+b)/(2*h), (r-l)/w, (b-t)/h]


def annotated(source, rows, read):
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(rows.decode("utf8"))):
        groups[row["filename"]].append(row)
    for key, group in sorted(groups.items()):
        raw = read(key)
        if raw is None:
            continue
        boxes, labels = [], set()
        for row in group:
            w, h = int(row["width"]), int(row["height"])
            cls = row["class"].strip().lower()
            labels.add(cls)
            if cls == "monkey":
                boxes.append(rect(*(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")), w, h))
        if not labels <= {"monkey", "person", "dog", "cat"}:
            raise ValueError(labels)
        yield screen(source, key, raw, boxes, "+".join(sorted(labels)), (w, h))


def kaggle():
    with zipfile.ZipFile(DATA / "small.zip") as z:
        for split in ("train", "test"):
            prefix = "yolo-animal-detection-small/" + split + "/"
            yield from annotated("small", z.read(split + ".csv"), lambda k: z.read(prefix+k))
    entries = index("intruder")
    limit = 350_000_000
    files = {Path(i.filename).name: i for i in entries
             if i.header_offset + i.compress_size + 256 < limit and "/images/test/" in i.filename}
    with (DATA / "intruder.prefix").open("rb") as fp:
        def read(k):
            if k in files:
                info = files[k]
                fp.seek(info.header_offset)
                return member(info, fp.read(info.compress_size+256))
        yield from annotated("intruder", member(entries[-4], (DATA / "intruder.test").read_bytes()), read)
    with zipfile.ZipFile(DATA / "crops.zip") as z:
        candidates = sorted(k for k in z.namelist() if k.startswith(("crop_images/", "some_more_images/", "test_crop_image/")))
        for i, key in enumerate(candidates):
            # Exclude obvious product, graphic, macro and montage examples on the review sheet.
            if i in {16,17,50,53,58,60,61,62,63,147,151,167,172,197,264,285,294,295,296,297,301}:
                yield dict(source="crop", key=key, status="review_exclusion")
                continue
            yield screen("crop", key, z.read(key), [], Path(key).parent.name.lower())


def scan(tag, rows):
    WORK.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with (WORK / (tag + ".jsonl")).open("w", encoding="utf8") as fh:
        for item in rows:
            counts[item["status"]] += 1
            print(json.dumps(item), file=fh)
    print(tag, counts, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if tag in {"legacy", "kyoto", "kaggle"}:
            scan(tag, globals()[tag]())
