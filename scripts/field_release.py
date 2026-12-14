"""Stage the reviewed additions against a frozen release 3 without changing its files."""
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import unify
from field_collection import IMAGES, ROOT, read
from field_review import PRED, catalog
from review_page import write_page

STAGE = Path("data/cache/field_release")
ARCHIVE = Path("data/raw/release-3")
DECISIONS = ROOT/"reviewed.json"
LOCAL = {
    "710980660":[[0,10,249,179]], "710980641":[[118,82,208,155]],
    "703256895":[[101,50,165,133]], "675832012":[[35,31,170,179]],
    "518514448":[[47,20,213,211],[57,81,123,199]],
    "415293303":[[100,78,148,161]], "372696895":[[133,104,195,145]],
    "340066834":[[113,60,155,132]],
}


def candidates():
    metadata = catalog()
    proposals = read(PRED)
    for key,decision in read(DECISIONS).items():
        m = metadata[key]
        path = IMAGES/(key+".jpg")
        proposal = proposals[key]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=proposal["sha256"]:
            raise ValueError(f"Changed image {key}")
        if decision.get("manual"):
            boxes = unify.grid(decision["manual"],(192,144))
            method = "manual"
        else:
            boxes = [b[:4] for b in proposal["objects"]]
            method = "YOLOWorld proposal"
        if not boxes:
            raise ValueError(f"Missing boxes {key}")
        tag = decision.get("context",m["context"])
        if tag in ("night_candidate","farm_candidate","lowlight_candidate","farm_search","settlement_candidate"):
            tag = "observation"
        row = dict(uid="field4_"+key, key=key, path=path, boxes=boxes,
                   annotation="draft",method=method,context=tag,
                   contributor=unify.contributor_hash(m["credit"],m.get("account") or m["group"]))
        row.update({k:m[k] for k in ("species","license","source","region","reference","group","credit","observed")})
        if m.get("license_url"):
            row["license_url"]=m["license_url"]
        if m["context"] in ("Pashupatinath","Swayambhunath"):
            row["site"]=m["context"]
        yield row
    folder = Path("data/review/nepal")
    credit = read(folder/"credits.json")
    for key,rects in LOCAL.items():
        m = credit[key]
        r = unify.photo(key,m,folder/m["file"],unify.grid(rects,(250,225)),"test","local_recheck",{})
        r["method"]="manual"
        yield r
    if not (unify.MORE/"primat/labels.json").exists():
        raise FileNotFoundError("Prepare the PriMAT test subset with scripts/primat_test.py")
    for r in unify.videos():
        if r["context"]=="test":
            yield r


def restricted(row):
    return "nc" in row["license"].lower()


def identifiers(row):
    for field in ("group","sequence","contributor","site"):
        if row.get(field):
            yield (field,row[field])


def allocate(original,extra):
    """Never move a baseline image or put restricted photos in default splits."""
    assigned = {token:r["split"] for r in original for token in identifiers(r)}
    keep,skipped = [],[]
    for r in sorted(extra,key=lambda a:(restricted(a),a["uid"])):
        inherited = {assigned[token] for token in identifiers(r) if token in assigned}
        if len(inherited)>1 or (restricted(r) and inherited-{"research"}):
            skipped.append(dict(uid=r["uid"],reason="incompatible groups or terms"))
            continue
        r["split"]=next(iter(inherited),"research" if restricted(r) else "train")
        for token in identifiers(r):
            assigned[token]=r["split"]
        keep.append(r)
    return keep,skipped


def build():
    if STAGE.exists():
        raise FileExistsError(STAGE)
    base = ARCHIVE if ARCHIVE.exists() else unify.ACTIVE
    if read(base/"eda.json")!=read(Path("docs/eda-release-3.json")):
        raise ValueError("Expected release 3")
    original = list(unify.records(base/"manifest.jsonl"))
    for r in original:
        r["path"]=base/r["split"]/"images"/(r["uid"]+".jpg")
        # Search keywords like 'temple' cannot establish the species.
        if r["source"]=="kyoto_oid" and r["context"]=="nepal_india_wild":
            r["previous_species_tag"]=r["species"]
            r["species"]="unspecified"
            r["context"]="openimages_macaque"
    additions,skipped=allocate(original,list(candidates()))
    for r in additions:
        r["release"]=4
        r["boxes"]=[[round(v,9) for v in box] for box in r["boxes"]]
    with ThreadPoolExecutor(5) as pool:
        for row,fingerprint in zip(additions,pool.map(unify.fingerprint,[r["path"] for r in additions])):
            row.update(fingerprint)
    rows,similar=unify.dedup(original+additions)
    if [r["uid"] for r in rows[:len(original)]]!=[r["uid"] for r in original]:
        raise ValueError("Baseline changed")
    unify.validate(rows)
    for split in unify.SPLITS:
        for kind in ("images","labels"):
            (STAGE/split/kind).mkdir(parents=True)

    def export(r):
        name=r["uid"]
        dest=STAGE/r["split"]
        shutil.copyfile(r.pop("path"),dest/"images"/(name+".jpg"))
        label=dest/"labels"/(name+".txt")
        if r.get("release")==4:
            label.write_text("".join("0 "+" ".join(f"{v:.9f}" for v in b)+"\n" for b in r["boxes"]))
        else:
            shutil.copyfile(base/r["split"]/"labels"/label.name,label)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(export,rows))
    with (STAGE/"manifest.jsonl").open("w",encoding="utf8") as f:
        for r in rows:
            print(json.dumps(r),file=f)
    (STAGE/"data.yaml").write_text(unify.CONFIG)
    (STAGE/"eda.json").write_text(json.dumps(unify.summary(rows),indent=2)+"\n")
    (STAGE/"duplicates.json").write_text(json.dumps(dict(baseline=read(base/"duplicates.json"),
        similar=similar,conflicts=skipped),indent=2))
    (STAGE/"NOTICE.txt").write_text((base/"NOTICE.txt").read_text(encoding="utf8")+
        "\nRelease 4. See docs/release-4.md and manifest.jsonl for source credits, licenses and restrictions.\n"
        "New photographs resized and re-encoded as JPEG with provisional YOLO boxes. "
        "PriMAT research frames sampled at 1 fps before similarity filtering. "
        "Noncommercial material is restricted to research. Do not redistribute this mixed collection.\n",encoding="utf8")
    new = rows[len(original):]
    print("Additions",len(new),"by split",Counter(r["split"] for r in new),
          "by scene",Counter(r["context"] for r in new),"conflicts",len(skipped),"similar",len(similar),flush=True)
    unify.verify(STAGE)
    write_page(STAGE)


if __name__=="__main__":
    build()
