"""Filter screened candidates, balance the training set and verify a staged release."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

from urllib.parse import urlsplit

from PIL import Image, ImageStat

import unify
import training_mix
from fetch_release6 import ROOT, TMP, PREVIOUS
from review_page import write_page

STAGE = Path("data/cache/release6")
REVIEW = Path("scripts/release6_review.json")
QUARANTINE = Path("scripts/release6_quarantine.json")
TEST_INDEX = Path("data/raw/expansion/openimages/csv/test_rot.csv")
POOLS = ("obs", "kyoto", "oid", "wcs", "farm", "rural")


def read_rows():
    for pool in POOLS:
        path = ROOT/(pool+".json")
        if path.exists():
            for r in unify.read(path):
                yield pool, r


def metrics(path):
    f = unify.fingerprint(path)
    with Image.open(path) as im:
        im.draft("RGB", (100,100))
        gray = im.convert("L").resize((96,96))
        stat = ImageStat.Stat(gray)
        f.update(light=round(stat.mean[0],2), contrast=round(stat.stddev[0],2))
    return f


def cache_features(keys):
    path = TMP/"features.json"
    features = unify.read(path) if path.exists() else {}
    files = [(uid,ROOT/"images"/(uid+".jpg")) for uid in sorted(keys)]
    work = [(uid,p) for uid,p in files if uid not in features or
            hashlib.sha256(p.read_bytes()).hexdigest()!=features[uid]["sha256"]]
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(work),250):
            batch = work[i:i+250]
            features.update(zip([k for k,_ in batch],pool.map(metrics,[p for _,p in batch])))
            path.write_text(json.dumps(features))
            print("Checked",min(i+250,len(work)),len(work),flush=True)
    return features


def baseline():
    base = PREVIOUS if PREVIOUS.exists() else unify.ACTIVE
    if unify.read(base/"eda.json")!=unify.read(Path("docs/eda-release-5.json")):
        raise ValueError("Release 5 baseline required")
    return base,list(unify.records(base/"manifest.jsonl"))


def test_metadata(rows):
    """Recover the original photo pages and rotation flags missing in Intruder."""
    ids = {Path(r["key"]).stem for r in rows if r["source"] == "intruder"}
    with TEST_INDEX.open(encoding="utf-8-sig", newline="") as f:
        meta = {r["ImageID"]: r for r in csv.DictReader(f) if r["ImageID"] in ids}
    if ids != meta.keys():
        raise ValueError("Incomplete Open Images test metadata")
    return meta


def flickr_user(row, meta):
    if row["source"] == "intruder":
        url = meta[Path(row["key"]).stem]["OriginalLandingURL"]
    else:
        url = row.get("reference", "")
    parsed = urlsplit(url)
    parts = parsed.path.lower().strip("/").split("/")
    if parsed.hostname in ("flickr.com", "www.flickr.com") and len(parts) >= 2 and parts[0] == "photos":
        return parts[1]
    return None


def check_accounts(rows, meta):
    owners = {}
    for r in rows:
        user = flickr_user(r, meta)
        if user and owners.setdefault(user, r["split"]) != r["split"]:
            raise ValueError("Flickr account crosses splits at " + r["uid"])


def audit_previous(rows, meta, decisions):
    if decisions.keys() - {r["uid"] for r in rows}:
        raise ValueError("Unknown baseline review ID")
    other = {flickr_user(r, meta) for r in rows if r["split"] != "test"} - {None}
    kept, excluded = [], []
    for r in rows:
        reason = decisions.get(r["uid"])
        if r["source"] == "intruder":
            record = meta[Path(r["key"]).stem]
            if float(record["Rotation"] or 0):
                reason = "rotation flag"
            elif flickr_user(r, meta) in other:
                reason = "shared photographer"
        if reason:
            excluded.append(dict(uid=r["uid"], split=r["split"], reason=reason))
        else:
            kept.append(r)
    check_accounts(kept, meta)
    return kept, excluded


def select(rows, decisions, meta):
    poolrows = {r["uid"]:(pool,r) for pool,r in read_rows() if r["uid"] in decisions}
    if set(poolrows)!=set(decisions):
        raise ValueError("Missing reviewed source rows")
    features = cache_features(poolrows)
    existing = {r["uid"] for r in rows}
    history = {}
    keys = set()
    for n in range(1,5):
        for r in unify.records(Path(f"data/raw/release-{n}/manifest.jsonl")):
            if r.get("status","kept")=="kept" and r["uid"] not in existing and "normal" in r and "mirror" in r:
                history[r["uid"]]=r
    for r in rows+list(history.values()):
        keys.add((r["source"],Path(r["key"]).stem))
    skipped=[]
    available=[]
    held={(k,r[k]) for r in rows if r["split"]!="train" for k in ("contributor","sequence","group","site") if r.get(k)}
    held_users = {flickr_user(r, meta) for r in rows if r["split"] != "train"} - {None}
    for uid,(pool,r) in poolrows.items():
        f=features[uid]
        decision=decisions[uid]
        if isinstance(decision,dict):
            r['boxes']=unify.grid(decision["rectangles"],(300,210))
            r["method"]="manual"
            decision=decision["digest"]
        if f['sha256']!=decision:
            raise ValueError("Reviewed file changed "+uid)
        reason=None
        if uid in existing or uid in history or (r['source'],Path(r['key']).stem) in keys:
            reason="previous image"
        elif flickr_user(r, meta) in held_users or any(
                (k,r[k]) in held for k in ("contributor","sequence","group","site") if r.get(k)):
            reason="holdout"
        elif f["contrast"]<10 or f["light"]<12 or f["light"]>242:
            reason="exposure"
        elif min(f["width"],f["height"])<205:
            reason="resolution"
        elif not r["boxes"] and (pool in ("kyoto","obs") or "monkey" in r["context"] or "macaque" in r["context"]):
            reason="missing positive"
        elif any(min(w*f["width"],h*f["height"])<7 or w*h>.83 for x,y,w,h in r["boxes"]):
            reason="box size"
        elif any(unify.box_iou(a,b)>.80 for i,a in enumerate(r["boxes"]) for b in r["boxes"][i+1:]):
            reason="overlap"
        if reason:
            skipped.append(dict(uid=uid,reason=reason))
            continue
        r.pop("size",None)
        r.pop("url",None)
        r.update({k:v for k,v in f.items() if k not in ("light","contrast")})
        r.update(split="train",release=6,pool=pool)
        r["boxes"]=[[round(x,9) for x in b] for b in r["boxes"]]
        if pool=="oid":
            r["annotation_source"]="https://www.kaggle.com/datasets/tarunbisht11/intruder-detection"
            r["annotation_terms"]="Open Database License and Database Contents License"
        available.append(r)
    # Compare with old snapshots too. Never reintroduce a previously removed frame.
    universe=rows+list(history.values())
    compared,dups=unify.dedup(universe+available)
    removed={r["uid"] for r in dups if r["uid"] in poolrows}
    skipped.extend(dict(r,reason="similar") for r in dups if r["uid"] in removed)
    accepted=[r for r in available if r["uid"] not in removed]
    print("Available",Counter((r["pool"],bool(r["boxes"])) for r in accepted),
          Counter(r["reason"] for r in skipped),flush=True)
    return accepted,skipped


def balanced(original,accepted):
    """Keep independent evaluation intact. Fill the training deficit deterministically."""
    train=[r for r in original if r["split"]=="train"]
    positives=[r for r in accepted if r["boxes"]]
    negatives=[r for r in accepted if not r["boxes"]]
    need=sum(1 if r["boxes"] else -1 for r in train)+len(positives)
    if not 0<=need<=len(negatives):
        raise ValueError(f"Need {need} backgrounds, have {len(negatives)}")
    def priority(r):
        source_rank={"farm":0,"rural":1,"wcs":2}.get(r["pool"],3)
        return source_rank,hashlib.sha256(r["uid"].encode()).hexdigest()
    negatives.sort(key=priority)
    return positives+negatives[:need],negatives[need:]


def build():
    if STAGE.exists():
        raise FileExistsError(STAGE)
    base,original=baseline()
    meta=test_metadata(original)
    rows,excluded=audit_previous(original,meta,unify.read(QUARANTINE))
    print("Excluded",Counter(r["reason"] for r in excluded),flush=True)
    accepted,skipped=select(original,unify.read(REVIEW),meta)
    added,spare=balanced(rows,accepted)
    if len(added)-len(excluded)<1000:
        raise ValueError("Insufficient net additions")
    combined=rows+added
    unify.validate(combined)
    check_accounts(combined,meta)
    if unify.dedup(combined)[1]:
        raise ValueError("Duplicate rows")
    for split in unify.SPLITS:
        for kind in ("images","labels"):
            (STAGE/split/kind).mkdir(parents=True)

    def export(r):
        dest=STAGE/r["split"]
        uid=r["uid"]
        label=dest/"labels"/(uid+".txt")
        if r.get("release")==6:
            img=ROOT/"images"/(uid+".jpg")
            label.write_text("".join("0 "+" ".join(f"{x:.9f}" for x in b)+"\n" for b in r["boxes"]))
        else:
            img=base/r["split"]/"images"/(uid+".jpg")
            shutil.copyfile(base/r["split"]/"labels"/label.name,label)
        shutil.copyfile(img,dest/"images"/img.name)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(export,combined))
    with (STAGE/"manifest.jsonl").open("w",encoding="utf8") as f:
        for r in combined:
            print(json.dumps(r),file=f)
    training_mix.install(STAGE, combined)
    (STAGE/"eda.json").write_text(json.dumps(unify.summary(combined),indent=2)+"\n")
    (STAGE/"duplicates.json").write_text(json.dumps(dict(
        prior="data/raw/release-5/duplicates.json",filtered=skipped,quarantine=excluded,
        unused_backgrounds=[r["uid"] for r in spare]),indent=2))
    (STAGE/"NOTICE.txt").write_text((base/"NOTICE.txt").read_text(encoding="utf8")+
        "\nRelease 6. Private development only. See docs/release-6.md and per-image source credits.\n"
        "JPEG resizing and YOLO conversion. Open Images photos CC BY 2.0. Tarun Bisht, Intruder Detection, "
        "ODbL and Database Contents License. MacaquePose, Labuguen et al. (2020), doi:10.3389/fnbeh.2020.581154. "
        "AgriField component rights require review. No mixed collection redistribution.\n",encoding="utf8")
    print("Staged",len(combined),"added",len(added),flush=True)
    unify.verify(STAGE)
    write_page(STAGE)


if __name__=="__main__":
    if "--cache" in sys.argv:
        cache_features({r["uid"] for _,r in read_rows() if (ROOT/"images"/(r["uid"]+".jpg")).exists()})
    else:
        build()
