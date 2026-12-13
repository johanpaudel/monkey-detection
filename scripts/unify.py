"""Build a single private YOLO release from the saved source snapshots."""
import argparse
import hashlib
import io
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from prepare_dataset import dhash, RESIZE
from review_page import write_page

DATA = Path("data")
RAW = DATA / "raw"
BASE = RAW / "release-1"
MORE = RAW / "conservation"
CHECKS = DATA / "research/checks"
ACTIVE = DATA / "unified"
STAGE = DATA / "cache/release2"
SPLITS = ("test", "valid", "research", "train")
CONFIG = "train: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['monkey']\n"
TERMS = {
    "ZooC": "MacaquePose CC BY 2.0 photos, CC BY 4.0 annotations",
    "ZooD": "MacaquePose CC BY 2.0 photos, CC BY 4.0 annotations",
    "small": "Kaggle CC BY 4.0",
    "legacy": "Roboflow CC BY 4.0, verify underlying rights",
    "crop": "Kaggle Other, rights review required",
    "field": "AgriField-40K CC BY-SA 4.0, verify component rights",
    "intruder": "Kaggle database terms, verify underlying rights",
}


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def checked(boxes):
    for x, y, w, h in boxes:
        if not (0 < w <= 1 and 0 < h <= 1 and
                w/2-1e-7 <= x <= 1-w/2+1e-7 and h/2-1e-7 <= y <= 1-h/2+1e-7):
            raise ValueError(f"Invalid YOLO geometry {(x,y,w,h)}")
    return boxes


def labels(root, key):
    boxes = []
    for line in (root/"labels"/(key+".txt")).read_text().splitlines():
        cls, *box = line.split()
        if cls != "0":
            raise ValueError(key)
        boxes.append(list(map(float, box)))
    return checked(boxes)


def grid(rectangles, size):
    w, h = size
    return checked([[(l+r)/(2*w), (t+b)/(2*h), (r-l)/w, (b-t)/h] for l,t,r,b in rectangles])


def original(root):
    flags = set(Path("scripts/review_flags.txt").read_text().split())
    for r in records(root/"manifest.jsonl"):
        if r["status"] != "kept":
            continue
        uid, source = r["uid"], r["source"]
        if uid in flags:
            if r["split"] != "train" or not r["boxes"]:
                raise ValueError(uid)
            flags.remove(uid)
            continue
        yield dict(uid=uid, split=r["split"], source=source, key=r["key"], context=r["label"],
                   path=root/r["split"]/"images"/(uid+".jpg"), boxes=r["boxes"],
                   species="Macaca mulatta" if source in ("ZooC","ZooD") else "unspecified",
                   group="cluster:"+str(r["cluster"]), license=TERMS[source], annotation="release-1")
    if flags:
        raise ValueError("Review IDs do not match source snapshot")


def observation_ids():
    ids = {}
    for page in [RAW/"indexes/Macaca.json", RAW/"indexes/Semnopithecus.json",
                 MORE/"Nepal-300.json", MORE/"Nepal-600.json", MORE/"Nepal-langur.json"]:
        for row in read(page)["results"]:
            url = "https://www.gbif.org/occurrence/"+str(row["key"])
            ids[url] = row.get("references") or row.get("occurrenceID") or url
    for page in (MORE/"region-Macaca.json", MORE/"region-Semnopithecus.json", RAW/"indexes/primates.json"):
        for row in read(page)["results"]:
            ids[row["uri"]] = row["user"]["login"]
    return ids


def photo(key, r, path, boxes, split, context, ids):
    url = r["source"]
    obs = ids.get(url, url) if "gbif.org" in url else url
    name = r["credit"].split(",")[0].removeprefix("(c) ").strip().casefold()
    if name == "no rights reserved":
        name = ids.get(obs, obs)
    if "inaturalist.org/observations/" in obs:
        obs = "inat:"+obs.rstrip("/").split("/")[-1]
    if not boxes or not r["credit"]:
        raise ValueError(key)
    if "nc" in r["license"].lower():
        split = "research"
    return dict(uid="photo_"+key, source="observation", key=key, group=obs, split=split,
                context=context, region=r.get("region","field report"), species=r["species"],
                reference=url, credit=r["credit"], license=r["license"], path=path,
                annotation="draft", boxes=boxes, observed=r.get("observed"),
                contributor=hashlib.sha256(name.encode()).hexdigest()[:20])


def camera(r, boxes, split, path, context, draft=False):
    names = r["species"] if draft else "+".join(sorted({b["species"] for b in r["boxes"]}))
    return dict(uid="wcs_"+r["id"], source="WCS", key=r["id"], context=context,
                group="wcs:"+str(r["location"]), sequence=r["sequence"], split=split,
                region=r["country"], observed=r["timestamp"], species=names.capitalize(),
                reference=r["source"], credit="Wildlife Conservation Society",
                license="CDLA-Permissive-1.0", annotation="draft" if draft else "WCS",
                boxes=boxes, path=path)


def stills():
    manual = read(Path("scripts/conservation_labels.json"))
    ids = observation_ids()
    credits = read(DATA/"review/nepal/credits.json")
    credits.update({Path(r["file"]).stem:r for r in read(DATA/"review/farms/credits.json")})
    prior = {r["id"]:r for r in read(DATA/"research/wcs/manifest.json")}
    for r in read(CHECKS/"manifest.json"):
        key, tag = r["key"], r["group"]
        root = CHECKS/tag/"val"
        path = root/"images"/(key+".jpg")
        boxes = labels(root, key)
        if len(boxes) != r["boxes"] or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(key)
        if tag.startswith("wcs_"):
            yield camera(prior[key], boxes, "test", path, tag[4:])
        else:
            yield photo(key, credits[key], path, boxes, "test", tag.split("_")[0], ids)
    for r in read(MORE/"extra.json"):
        if r["id"] in manual["wcs"]:
            boxes = grid([manual["wcs"][r["id"]]], manual["wcs_grid"])
            yield camera(r, boxes, "test", MORE/"wcs"/(r["id"]+".jpg"), "local_species_abroad", True)
    for r in read(MORE/"selected.json"):
        if r["id"] in manual["skip_wcs"]:
            continue
        w, h = r["size"]
        tag = r["group"]
        boxes = [] if tag == "night" else [
            [(x+a/2)/w, (y+b/2)/h, a/w, b/h] for x,y,a,b in (obj["xywh"] for obj in r["boxes"])]
        yield camera(r, boxes, "train", MORE/"wcs"/r["file"],
                     "night_distractor" if tag == "night" else tag+"_proxy")
    folder = MORE/"nepal"
    credits = read(folder/"credits.json")
    for key, rectangles in manual["photos"].items():
        r = credits[key]
        boxes = grid(rectangles, manual["photo_grid"])
        yield photo(key, r, folder/r["file"], boxes, "train", "extension", ids)


def video(key, path, boxes, partition):
    clip, n = key.rsplit("_",1)
    if not boxes:
        raise ValueError(key)
    return dict(uid="primat_"+key, split="research", source="PriMAT", key=key,
                context=partition, group="video:"+clip, sequence=clip, frame=int(n), path=path,
                species="Macaca assamensis", reference="https://doi.org/10.25625/CMQY0Q",
                license="CC BY-NC-SA 4.0", credit="Richard Vogg", region="Thailand",
                annotation="PriMAT", boxes=boxes)


def videos():
    root = DATA/"research/primat-research/val"
    for path in sorted((root/"images").glob("*.jpg")):
        key = path.stem
        if (int(key.rsplit("_",1)[1])-1) % 30 == 0:
            yield video(key, path, labels(root, key), "eval")
    extra = MORE/"primat/labels.json"
    if extra.exists():
        for clip, r in read(extra).items():
            for key, boxes in r["sampled"].items():
                if (int(key.rsplit("_",1)[1])-1) % r["fps"] == 0:
                    yield video(key, extra.parent/(key+".jpg"), boxes, "test")


def fingerprint(path):
    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as img:
        img.load()
        if img.getexif().get(274, 1) != 1:
            raise ValueError(f"Orientation requires review {path}")
        mono = img.convert("L").resize((96,96), RESIZE)
        return dict(sha256=hashlib.sha256(payload).hexdigest(), width=img.width, height=img.height,
                    normal=dhash(mono), mirror=dhash(ImageOps.mirror(mono)))


def dedup(rows):
    hashes = np.empty((len(rows), 2), dtype=np.uint64)
    digests = {}
    kept, removed = [], []
    for r in rows:
        n = len(kept)
        duplicate = digests.get(r["sha256"])
        for h in (r["normal"], r["mirror"]):
            if duplicate:
                break
            matches = np.flatnonzero(np.bitwise_count(hashes[:n] ^ np.uint64(h)) <= 4)
            if len(matches):
                duplicate = kept[matches[0]//2]["uid"]
        if duplicate:
            removed.append(dict(uid=r["uid"], match=duplicate, split=r["split"]))
            continue
        hashes[n] = r["normal"], r["mirror"]
        digests[r["sha256"]] = r["uid"]
        kept.append(r)
    return kept, removed


def partition(rows):
    # Keep matching contributor credits together. Common names can over-group people.
    buckets = defaultdict(list)
    for r in rows:
        if r["source"] in ("observation", "WCS"):
            buckets[r.get("contributor", r["group"])].append(r)
    for key, bucket in buckets.items():
        existing = {r["split"] for r in bucket}
        if "research" in existing:
            split = "research"
        elif "test" in existing:
            split = "test"
        else:
            split = "valid" if int(hashlib.sha256(key.encode()).hexdigest(),16) % 5 == 0 else "train"
        for r in bucket:
            r["split"] = split


def validate(rows):
    groups, uids = {}, set()
    for r in rows:
        uid, split = r["uid"], r["split"]
        if uid in uids or split not in SPLITS or Path(uid).name != uid:
            raise ValueError(uid)
        uids.add(uid)
        for field in ("group", "sequence", "contributor"):
            if field in r and groups.setdefault((field,r[field]), split) != split:
                raise ValueError("Group crosses partitions "+r[field])
        if "nc" in r["license"].lower() and split != "research":
            raise ValueError("Restricted source "+uid)
        if not r["boxes"] and (r["source"] in ("observation","PriMAT") or
                               (r["source"]=="WCS" and r["context"]!="night_distractor")):
            raise ValueError("Unexpected empty label "+uid)
        checked(r["boxes"])


def metrics(rows):
    areas = [w*h for r in rows for x,y,w,h in r["boxes"]]
    pos = [r for r in rows if r["boxes"]]
    return dict(images=len(rows), positives=len(pos), backgrounds=len(rows)-len(pos),
                boxes=len(areas), below_1pct=sum(a < .01 for a in areas),
                below_quarter_pct=sum(a < .0025 for a in areas),
                median_area=round(float(np.median(areas)),6) if areas else None,
                multi_animal=sum(len(r["boxes"])>1 for r in rows),
                drafts=sum(r["annotation"]=="draft" for r in rows),
                positive_images_by_species=Counter(r["species"] for r in pos),
                by_source=Counter(r["source"] for r in rows))


def summary(rows):
    sources = defaultdict(list)
    for r in rows:
        sources[r["source"]].append(r)
    return dict(all=metrics(rows), default=metrics([r for r in rows if r["split"]!="research"]),
                splits={s:metrics([r for r in rows if r["split"]==s]) for s in SPLITS},
                sources={k:metrics(v) for k,v in sorted(sources.items())},
                cameras=Counter(r["context"] for r in sources["WCS"]),
                camera_locations=len({r["group"] for r in sources["WCS"]}),
                video_clips=len({r["group"] for r in sources["PriMAT"]}),
                observations=Counter(r["region"] for r in sources["observation"]))


def build(dest):
    if dest.exists():
        raise FileExistsError(f"Keep the existing release intact. Archive {dest} first.")
    rows = [*original(BASE), *stills(), *videos()]
    partition(rows)
    for r in rows:
        r["boxes"] = [[round(v,9) for v in box] for box in r["boxes"]]
    rows.sort(key=lambda r:(SPLITS.index(r["split"]),r["uid"]))
    validate(rows)
    print("Decoding",len(rows),"candidates",flush=True)
    with ThreadPoolExecutor(6) as pool:
        for r, data in zip(rows, pool.map(fingerprint, (r["path"] for r in rows))):
            r.update(data)
    rows, dropped = dedup(rows)
    print("Keeping",len(rows),"excluding",len(dropped),"similar images",flush=True)
    for split in SPLITS:
        for folder in ("images","labels"):
            (dest/split/folder).mkdir(parents=True)

    def export(r):
        uid = r["uid"]
        sub = dest/r["split"]
        shutil.copyfile(r.pop("path"), sub/"images"/(uid+".jpg"))
        txt = "".join("0 "+" ".join(f"{v:.9f}" for v in b)+"\n" for b in r["boxes"])
        (sub/"labels"/(uid+".txt")).write_text(txt)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(export, rows))
    with (dest/"manifest.jsonl").open("w",encoding="utf8") as f:
        for r in rows:
            print(json.dumps(r),file=f)
    (dest/"duplicates.json").write_text(json.dumps(dropped,indent=2)+"\n")
    (dest/"eda.json").write_text(json.dumps(summary(rows),indent=2)+"\n")
    (dest/"data.yaml").write_text(CONFIG)
    (dest/"NOTICE.txt").write_text(
        "Private development snapshot. See manifest.jsonl and docs/unified-dataset.md for credits and terms.\n"
        "Manual annotations are drafts. Empty labels are candidate backgrounds.\n"
        "research/ is excluded from data.yaml. Noncommercial research restrictions apply.\n"
        "PriMAT by Richard Vogg https://doi.org/10.25625/CMQY0Q CC BY-NC-SA 4.0\n"
        "https://creativecommons.org/licenses/by-nc-sa/4.0/ Video sampled at 1 fps, boxes converted to YOLO.\n"
        "WCS Camera Traps https://lila.science/datasets/wcscameratraps/ Boxes converted to YOLO.\n")


def verify(dest):
    rows = list(records(dest/"manifest.jsonl"))
    validate(rows)
    if not rows or dedup(rows)[1] or read(dest/"eda.json")!=summary(rows) or (dest/"data.yaml").read_text()!=CONFIG:
        raise ValueError("Manifest, config or statistics mismatch")
    for split in SPLITS:
        names = {r["uid"] for r in rows if r["split"]==split}
        for sub, ext in [("images",".jpg"),("labels",".txt")]:
            if not names or {uid+ext for uid in names} != {p.name for p in (dest/split/sub).iterdir()}:
                raise ValueError(f"Unexpected contents in {split}/{sub}")

    def check(r):
        root, uid = dest/r["split"], r["uid"]
        found = fingerprint(root/"images"/(uid+".jpg"))
        if any(r[k]!=v for k,v in found.items()) or labels(root,uid)!=r["boxes"]:
            raise ValueError(uid)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(check,rows))
    print("Verified",len(rows),"pairs and split isolation at",dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["build","verify"])
    parser.add_argument("--stage",action="store_true")
    args = parser.parse_args()
    out = STAGE if args.stage else ACTIVE
    if args.action=="build":
        build(out)
    verify(out)
    if args.action=="build":
        write_page(out)
