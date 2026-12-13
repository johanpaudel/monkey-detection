"""Validate development species evidence and export separate provisional review sets."""
import json
import hashlib
import shutil
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
from prepare_dataset import dhash, RESIZE, OUT as BASE

DATA = Path("data")
OUT = DATA / "research" / "checks"
NEPAL = DATA / "review/nepal"
WCS = DATA / "research/wcs"
# Visual check against the archived camera frame, not timestamp alone.
NIGHT = {"5c675962-92d5-11e9-ada7-000d3a74c7de", "7676f50c-92d5-11e9-8acf-000d3a74c7de",
         "76771c46-92d5-11e9-9458-000d3a74c7de", "7676f50e-92d5-11e9-ab98-000d3a74c7de"}


def read(path):
    return json.loads(path.read_bytes())


def review():
    with (BASE/"manifest.jsonl").open(encoding="utf8") as fh:
        kept = [r for r in map(json.loads, fh) if r["status"] == "kept"]
    original = {h for r in kept for h in (r["normal"], r["mirror"])}
    used = set()
    summary = {}
    flags = set(Path("scripts/review_flags.txt").read_text().split())
    training = [r for r in kept if r["split"] == "train"]
    if not flags <= {r["uid"] for r in training if r["boxes"] and r["source"] in ("legacy","small")}:
        raise ValueError("Review flags do not match this release")
    screened = [r for r in training if r["uid"] not in flags]
    (BASE/"reviewed.txt").write_text("".join("./train/images/"+r["uid"]+".jpg\n" for r in screened))
    (BASE/"reviewed.yaml").write_text("train: reviewed.txt\nval: valid/images\ntest: test/images\nnames: ['monkey']\n")
    summary["screened_train"] = dict(images=len(screened), positives=sum(bool(r["boxes"]) for r in screened),
        boxes=sum(len(r["boxes"]) for r in screened), flagged=len(flags),
        small=sum(b[2]*b[3] < .01 for r in screened for b in r["boxes"]))
    for split in ("train", "valid", "test", "all"):
        group = [r for r in kept if r["boxes"] and split in (r["split"],"all")]
        known = [r for r in group if r["source"] in ("ZooC","ZooD")]
        summary[split] = dict(positive_images=len(group), boxes=sum(len(r["boxes"]) for r in group),
            known_rhesus_images=len(known), known_rhesus_boxes=sum(len(r["boxes"]) for r in known),
            unspecified_images=len(group)-len(known))
    print(summary)
    rows = []

    def add(group, key, path, boxes, species, source):
        with Image.open(path) as im:
            mono = im.convert("L").resize((96,96), RESIZE)
            hashes = dhash(mono), dhash(ImageOps.mirror(mono))
        if any((h ^ old).bit_count() <= 4 for old in original for h in hashes):
            print("Excluded potential overlap", key)
            return
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in used:
            print("Duplicate", key)
            return
        used.add(digest)
        root = OUT/group
        for sub in ("images", "labels"):
            (root/"val"/sub).mkdir(exist_ok=True, parents=True)
        lines = []
        small = 0
        for x,y,w,h in boxes:
            if not (w>0 and h>0 and x>=0 and y>=0 and x+w<=1.000001 and y+h<=1.000001):
                raise ValueError(key)
            lines.append(f"0 {x+w/2:.9f} {y+h/2:.9f} {w:.9f} {h:.9f}\n")
            small += w*h < .01
        shutil.copyfile(path,root/"val/images"/(key+".jpg"))
        (root/"val/labels"/(key+".txt")).write_text("".join(lines))
        rows.append(dict(group=group,key=key,species=species,source=source,sha256=digest,boxes=len(boxes),small=small))

    credits = read(NEPAL/"credits.json")
    for key, coords in read(NEPAL/"draft-boxes.json").items():
        row = credits[key]
        boxes = [(l/300,t/200,(r-l)/300,(b-t)/200) for l,t,r,b in coords]
        group = "nepal_nc" if row["license"]=="cc-by-nc" else "nepal_open"
        add(group,key,NEPAL/row["file"],boxes,row["species"],row["source"])
    farm_boxes = {"551705720":[37,38,253,210], "575574169":[82,82,265,164],
                  "230806943":[48,55,182,226], "230808036":[177,64,303,196],
                  "763923878":[149,88,246,167], "763923913":[94,142,180,180]}
    farms = DATA/"review/farms"
    for row in read(farms/"credits.json"):
        key = Path(row["file"]).stem
        if key in farm_boxes:
            l,t,r,b = farm_boxes[key]
            group = "farms_nc" if row["license"]=="cc-by-nc" else "farms_open"
            add(group,key,farms/row["file"],[(l/320,t/240,(r-l)/320,(b-t)/240)],row["species"],row["source"])
    for row in read(WCS/"manifest.json"):
        if "file" not in row:
            continue
        group = row["group"]
        if group=="night_proxy" and row["id"] not in NIGHT:
            continue
        names = sorted({a["species"] for a in row["boxes"]})
        if group=="night_distractor" and ("unidentified" in names or row["timestamp"].endswith("00:00:00.000")):
            continue
        width,height = row["size"]
        boxes = [] if group=="night_distractor" else [
            (x/width,y/height,w/width,h/height) for x,y,w,h in (a["xywh"] for a in row["boxes"])]
        add("wcs_"+group,row["id"],WCS/row["file"],boxes,"+".join(names),row["source"])
    for group in sorted({r["group"] for r in rows}):
        group_rows = [r for r in rows if r["group"]==group]
        summary[group] = dict(images=len(group_rows),boxes=sum(r["boxes"] for r in group_rows),
            small=sum(r["small"] for r in group_rows),species_images=Counter(r["species"] for r in group_rows))
        print(group,summary[group])
        (OUT/group/"data.yaml").write_text("# Provisional evaluation only\ntrain: null\nval: val/images\nnames: ['monkey']\n")
        if {p.stem for p in (OUT/group/"val/images").glob("*.jpg")} != {r["key"] for r in group_rows}:
            raise ValueError("Stale output, rebuild in a fresh directory")
    (OUT/"manifest.json").write_text(json.dumps(rows,indent=2))
    obs = read(DATA/"raw/indexes/primates.json")["results"]
    obs = [r for r in obs if r["quality_grade"]=="research" and not r["captive"]
           and r["taxon"]["name"] in {"Macaca mulatta","Macaca assamensis","Semnopithecus schistaceus"}]
    summary["regional_records"] = dict(
        observations=Counter(r["taxon"]["name"] for r in obs),
        obscured=Counter(r["taxon"]["name"] for r in obs if r["obscured"]),
        per_observer_day=Counter(name for name,_,_ in {
            (r["taxon"]["name"],r["user"]["id"],r["observed_on"]) for r in obs}))
    summary["review_total"] = dict(images=len(rows),boxes=sum(r["boxes"] for r in rows),
        small=sum(r["small"] for r in rows),backgrounds=sum(not r["boxes"] for r in rows))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    review()
