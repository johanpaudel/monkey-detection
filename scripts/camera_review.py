"""Build a separate WCS challenge set. Labels are provisional until visual review."""
import io
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from PIL import Image, ImageStat

BASE = "https://storage.googleapis.com/public-datasets-lila/"
OUT = Path("data/research/wcs")
INDEX = Path("data/raw/indexes/wcs.zip")
TARGET = {"macaca mulatta", "macaca assamensis"}


def candidates():
    INDEX.parent.mkdir(exist_ok=True, parents=True)
    if not INDEX.exists():
        with urlopen(BASE+"wcs/wcs_20220205_bboxes_with_classes.zip", timeout=180) as resp:
            INDEX.write_bytes(resp.read())
    with zipfile.ZipFile(INDEX) as z:
        d = json.load(z.open(z.filelist[0]))
    names = {c["id"]: c["name"] for c in d["categories"]}
    annotations = defaultdict(list)
    for a in d["annotations"]:
        annotations[a["image_id"]].append(a)
    selected = []
    used = set()
    limits = {"distant_proxy": 60, "night_distractor": 60}
    for row in d["images"]:
        if row["country_code"] not in {"lao", "idn"} or row["corrupt"] or not row["file_name"].startswith("animals/"):
            continue
        if not isinstance(row["datetime"],str):
            continue
        boxes = annotations[row["id"]]
        species = {names[b["category_id"]] for b in boxes}
        if not species or not all(b.get("bbox") and not b["sequence_level_annotation"] for b in boxes):
            continue
        night = int(row["datetime"][11:13]) not in range(6,19)
        monkey = all(s.startswith("macaca ") for s in species)
        if monkey and species <= TARGET:
            group = "local_species_abroad"
        elif night and monkey:
            group = "night_proxy"
        elif monkey and max(a["bbox"][2]*a["bbox"][3] for a in boxes) < row["height"]*row["width"]*.01:
            group = "distant_proxy"
        elif night and row["country_code"] == "lao" and not monkey and not any(
                word in s for word in ("macaca", "primate", "unknown", "monkey", "langur", "human") for s in species):
            group = "night_distractor"
        else:
            continue
        if group in limits:
            if not limits[group] or (group,row["seq_id"]) in used:
                continue
            limits[group] -= 1
            used.add((group,row["seq_id"]))
        selected.append(dict(group=group, id=row["id"], source=BASE+"wcs-unzipped/"+row["file_name"],
                             country=row["country_code"], location=row["location"], sequence=row["seq_id"],
                             timestamp=row["datetime"], size=[row["width"],row["height"]],
                             boxes=[dict(species=names[a["category_id"]], xywh=a["bbox"]) for a in boxes]))
    return selected


def download(row):
    dest = OUT / row["group"] / (row["id"]+".jpg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urlopen(row["source"],timeout=60) as resp:
                data = resp.read()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if list(im.size) != row["size"]:
                raise ValueError("size mismatch")
            thumb = im.resize((80,60)).convert("RGB")
            row["luma"] = round(ImageStat.Stat(thumb.convert("L")).mean[0],1)
            row["gray"] = sum(max(pixel)-min(pixel) for pixel in thumb.getdata())/4800 < 4
        if not dest.exists():
            dest.write_bytes(data)
        row["file"] = dest.relative_to(OUT).as_posix()
    except (OSError,ValueError) as exc:
        print(row["id"],exc,flush=True)


if __name__ == "__main__":
    rows = candidates()
    print(len(rows),flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(download,rows))
    (OUT / "manifest.json").write_text(json.dumps(rows,indent=2))
    print(sum("file" in row for row in rows),"downloaded")
