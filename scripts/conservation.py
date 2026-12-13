"""Acquire a location-disjoint supplement from WCS and audit its larger sequence index."""
import io
import json
import random
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from PIL import Image

from camera_review import BASE, INDEX, TARGET

STORE = Path("data/raw/conservation")
PREVIOUS = Path("data/research/wcs/manifest.json")


def read(path):
    return json.loads(path.read_bytes())


def select():
    excluded = {r["location"] for r in read(PREVIOUS)}
    with zipfile.ZipFile(INDEX) as z:
        d = json.load(z.open(z.filelist[0]))
    categories = {c["id"]: c["name"] for c in d["categories"]}
    ann = defaultdict(list)
    for r in d["annotations"]:
        ann[r["image_id"]].append(r)
    choices = defaultdict(list)
    for i in d["images"]:
        if i["country_code"] not in ("lao","idn") or i["location"] in excluded:
            continue
        if i["corrupt"] or not i["file_name"].startswith("animals/") or not isinstance(i["datetime"],str):
            continue
        boxes = ann[i["id"]]
        if not boxes or not all(a.get("bbox") and not a["sequence_level_annotation"] for a in boxes):
            continue
        names = {categories[a["category_id"]] for a in boxes}
        hour = int(i["datetime"][11:13])
        area = max(a["bbox"][2]*a["bbox"][3] for a in boxes)/(i["width"]*i["height"])
        if all(s.startswith("macaca ") for s in names) and area <= .05:
            group = "tiny" if area < .01 else "medium"
        elif hour in (1,2,3,4,19,20,21,22,23) and all(s.split()[0] in {
            "muntiacus","prionailurus","hystrix","sus","paradoxurus","rusa","tragulus",
            "melogale","viverra","paguma","viverricula","arctonyx","herpestes","felis",
            "canis","bubalus","bos","gallus","tapirus","pardofelis","leopardus"
        } for s in names):
            group = "night"
        else:
            continue
        row = dict(id=i["id"], country=i["country_code"], location=i["location"],
                   sequence=i["seq_id"], timestamp=i["datetime"], size=[i["width"],i["height"]],
                   source=BASE+"wcs-unzipped/"+i["file_name"], group=group,
                   boxes=[dict(species=categories[a["category_id"]],xywh=a["bbox"]) for a in boxes])
        choices[group].append(row)
    seen = set()
    picks = []
    for key,limit in [("tiny",60),("medium",95),("night",108)]:
        pool = choices[key]
        random.Random(598).shuffle(pool)
        used = set()
        start = len(picks)
        for row in pool:
            if len(picks)-start == limit:
                break
            if row["sequence"] in seen or row["location"] in used:
                continue
            seen.add(row["sequence"])
            used.add(row["location"])
            picks.append(row)
        print(key,len(picks)-start,flush=True)
    return picks


def get(row):
    dest = STORE/"wcs"/(row["id"]+".jpg")
    for _ in range(3):
        try:
            if dest.exists():
                payload = dest.read_bytes()
            else:
                with urlopen(row["source"],timeout=55) as r:
                    payload = r.read()
            with Image.open(io.BytesIO(payload)) as im:
                im.load()
                if im.size != tuple(row["size"]):
                    raise ValueError(row["id"])
            if not dest.exists():
                dest.write_bytes(payload)
            row["file"] = dest.name
            return
        except OSError:
            continue
    print("Failed",row["id"],flush=True)


def audit():
    import ijson
    archive = STORE/"wcs-all.zip"
    if not archive.exists():
        with urlopen(BASE+"wcs/wcs_camera_traps.json.zip",timeout=200) as r:
            archive.write_bytes(r.read())
    with zipfile.ZipFile(INDEX) as z:
        boxed = {x["id"] for x in json.load(z.open(z.filelist[0]))["images"]}
    with zipfile.ZipFile(archive) as z:
        class CleanReader:
            def __init__(self, f):
                self.f = f

            def read(self, size=-1):
                block = self.f.read(size)
                # WCS uses unquoted NaN for missing timestamps. End on whole lines.
                return (block+self.f.readline()).replace(b": NaN",b": null") if block else b""

        def items(name):
            with z.open(z.filelist[0]) as f:
                yield from ijson.items(CleanReader(f),name+".item",use_float=True)
        with zipfile.ZipFile(INDEX) as b:
            names = {a["id"]:a["name"] for a in json.load(b.open(b.filelist[0]))["categories"]}
        label = {}
        for a in items("annotations"):
            if names.get(a["category_id"]) in TARGET and a["image_id"] not in boxed:
                label[a["image_id"]] = a["category_id"]
        real = {a["id"]:a["name"] for a in items("categories")}
        if any(real.get(i) != name for i,name in names.items() if name in TARGET):
            raise ValueError("Category IDs differ from WCS box metadata")
        rows = []
        for r in items("images"):
            if r["id"] in label and not r["corrupt"] and r["file_name"].startswith("animals/"):
                rows.append(dict(id=r["id"],species=real[label[r["id"]]],sequence=r["seq_id"],
                    country=r["country_code"],location=r["location"],size=[r["width"],r["height"]],
                    timestamp=str(r["datetime"]),source=BASE+"wcs-unzipped/"+r["file_name"]))
    print("Extra target candidates",len(rows),flush=True)
    (STORE/"extra.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    (STORE/"wcs").mkdir(exist_ok=True,parents=True)
    if "audit" in sys.argv:
        audit()
    else:
        picks = select()
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(get,picks))
        (STORE/"selected.json").write_text(json.dumps(picks,indent=2))
        print(sum("file" in p for p in picks),"verified")
