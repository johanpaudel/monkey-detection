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
EXP = RAW / "expansion"
CHECKS = DATA / "research/checks"
ACTIVE = DATA / "unified"
STAGE = DATA / "cache/release3"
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
NOTICE = (
    "Private development snapshot. See manifest.jsonl and docs/release-3.md for credits and terms.\n"
    "Manual and auto-reviewed draft annotations should be checked before production release.\n"
    "research/ is excluded from data.yaml. Noncommercial research restrictions apply.\n"
    "Open Images V5 https://storage.googleapis.com/openimages/web/index.html CC BY 2.0 photos, CC BY 4.0 boxes.\n"
    "MacaquePose https://www.pri.kyoto-u.ac.jp/datasets/macaquepose/index.html CC BY 2.0 photos, CC BY 4.0 annotations.\n"
    "iNaturalist / GBIF / Wikimedia Commons field observations under CC0, CC BY, and CC BY-SA terms.\n"
    "PriMAT by Richard Vogg https://doi.org/10.25625/CMQY0Q CC BY-NC-SA 4.0.\n"
    "WCS Camera Traps https://lila.science/datasets/wcscameratraps/ CDLA-Permissive-1.0.\n"
    "AgriField-40K https://huggingface.co/datasets/dtu-pcas/AgriField-40K CC BY-SA 4.0.\n"
)


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def box_iou(a, b):
    ix = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    iy = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def dedup_boxes(boxes, iou_threshold=0.85):
    """Suppress duplicate proposal boxes targeting the same animal."""
    kept = []
    for box in checked(boxes):
        if any(box_iou(box, prev) > iou_threshold for prev in kept):
            continue
        kept.append(box)
    return kept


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


def contributor_hash(credit, fallback):
    name = (credit or "").split(",")[0].removeprefix("(c) ").strip().casefold()
    if not name or name == "no rights reserved":
        name = str(fallback)
    return hashlib.sha256(name.encode()).hexdigest()[:20]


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


def expansion():
    dec = read(Path("scripts/expansion_decisions.json"))
    oid_keep = dec["oid_pos_keep"]
    oid_neg_exc = set(dec["oid_neg_exclude"])
    k_exc = set(dec["kyoto_exclude"])
    fo_exc = set(dec["field_obs_exclude"])

    # 1. Open Images V5 reviewed positives + visually verified distractors
    oid_meta = EXP / "openimages/oid_meta.json"
    if oid_meta.exists():
        for r in read(oid_meta):
            if r["kind"] == "oid_pos":
                if r["id"] not in oid_keep:
                    continue
                boxes = checked(r["boxes"])
                species = oid_keep[r["id"]]
            else:
                if not r["context"].startswith("distractor_") or r["id"] in oid_neg_exc:
                    continue
                boxes = []
                species = "unspecified"
            yield dict(
                uid=r["id"], source="openimages", key=r["image_id"],
                group="oid:" + r["image_id"], split="train", context=r["context"],
                species=species, reference=r["reference"], credit=r["credit"],
                license=r["license"], annotation="OpenImages", boxes=boxes,
                path=EXP / "openimages" / r["file"],
                contributor=contributor_hash(r["credit"], r["image_id"]),
            )

    # 2. Kyoto MacaquePose Open Images in-the-wild subset
    k_meta = EXP / "kyoto_oid/kyoto_oid_meta.json"
    if k_meta.exists():
        for r in read(k_meta):
            if r["id"] in k_exc:
                continue
            yield dict(
                uid=r["id"], source="kyoto_oid", key=r["image_id"],
                group="kyotooid:" + r["image_id"], split="train",
                context="nepal_india_wild" if r.get("kw_hit") else "openimages_macaque",
                species="Macaca mulatta" if r.get("kw_hit") else "unspecified",
                reference=r["reference"], credit=r["credit"], license=r["license"],
                annotation="MacaquePose", boxes=checked(r["boxes"]),
                path=EXP / "kyoto_oid" / r["file"],
                contributor=contributor_hash(r["credit"], r["image_id"]),
            )

    # 3. Reviewed iNat/GBIF/Wikimedia field observations (open licenses only)
    fo_meta = EXP / "field_obs/auto_boxes.json"
    if fo_meta.exists():
        for r in read(fo_meta):
            if r["id"] in fo_exc:
                continue
            if "nc" in r["license"].lower() or not r["boxes"]:
                raise ValueError(r["id"])
            yield dict(
                uid="exp_" + r["id"], source=r["source"], key=r["id"],
                group=r["group"], split="train", context=r["context"],
                region=r["region"], species=r["species"], reference=r["reference"],
                credit=r["credit"], license=r["license"], annotation="draft",
                boxes=checked(r["boxes"]), observed=r.get("observed"),
                path=EXP / "field_obs" / r["file"],
                contributor=contributor_hash(r["credit"], r["contributor"]),
            )

    # 4. WCS location-disjoint day distractors
    wcs_meta = EXP / "wcs_more/wcs_more_meta.json"
    if wcs_meta.exists():
        for r in read(wcs_meta):
            yield dict(
                uid="wcs_" + r["id"], source="WCS", key=r["id"],
                context=r["context"], group="wcs:" + str(r["location"]),
                sequence=r["sequence"], split="train", region=r["country"],
                observed=r["timestamp"], species=r["species"],
                reference=r["reference"], credit="Wildlife Conservation Society",
                license="CDLA-Permissive-1.0", annotation="WCS",
                boxes=checked(r["boxes"]), path=EXP / "wcs_more" / r["file"],
            )

    # 5. AgriField-40K crop field backgrounds
    af_meta = EXP / "agrifield_more/agrifield_meta.json"
    if af_meta.exists():
        for r in read(af_meta):
            yield dict(
                uid="field_" + r["id"], source="field", key=r["id"],
                group="agrifield:" + r["id"], split="train", context="agricultural",
                species="unspecified", license=TERMS["field"],
                annotation="release-3", boxes=[],
                path=EXP / "agrifield_more" / r["file"],
            )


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
    """Keep contributor, observation, sequence, site, and camera-site connected components in one split."""
    sources = {"observation", "WCS", "openimages", "kyoto_oid", "wikimedia"}
    indices = [i for i, r in enumerate(rows) if r["source"] in sources]
    parent = {i: i for i in indices}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[rb] = ra

    seen = {}
    for i in indices:
        r = rows[i]
        for field in ("group", "sequence", "contributor", "site"):
            val = r.get(field)
            if val is None or val == "":
                continue
            token = (field, val)
            if token in seen:
                join(i, seen[token])
            else:
                seen[token] = i

    comps = defaultdict(list)
    for i in indices:
        comps[root(i)].append(rows[i])

    for bucket in comps.values():
        existing = {r["split"] for r in bucket}
        if "research" in existing or any("nc" in r.get("license", "").lower() for r in bucket):
            split = "research"
        elif "test" in existing:
            split = "test"
        else:
            key = min(r.get("contributor") or r.get("group") or r.get("uid", "") for r in bucket)
            split = "valid" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5 == 0 else "train"
        for r in bucket:
            r["split"] = split


def validate(rows):
    groups, uids = {}, set()
    for r in rows:
        uid, split = r["uid"], r["split"]
        if uid in uids or split not in SPLITS or Path(uid).name != uid:
            raise ValueError(uid)
        uids.add(uid)
        for field in ("group", "sequence", "contributor", "site"):
            val = r.get(field)
            if val and groups.setdefault((field, val), split) != split:
                raise ValueError(f"{field} crosses partitions {val}")
        if "nc" in r["license"].lower() and split != "research":
            raise ValueError("Restricted source "+uid)
        if not r["boxes"] and (r["source"] in ("observation", "PriMAT", "wikimedia", "kyoto_oid") or
                               (r["source"] == "WCS" and r["context"] not in ("night_distractor", "day_distractor"))):
            raise ValueError("Unexpected empty label "+uid)
        boxes = checked(r["boxes"])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if box_iou(boxes[i], boxes[j]) > 0.85:
                    raise ValueError(f"Duplicate overlapping boxes {uid}")


def balance_species(rows):
    """Preserve empirical Pokhara/Kaski crop-raiding proportions (23:6:2) in train and valid."""
    drop_uids = set()
    dropped = []
    for sp in ("train", "valid"):
        assamese = [r for r in rows if r["split"] == sp and r["boxes"] and r["species"] == "Macaca assamensis"]
        n_a = len(assamese)
        if not n_a:
            continue
        target_rhesus = round(n_a * 23 / 6)
        target_langur = max(1, round(n_a * 2 / 6))

        rhesus = [r for r in rows if r["split"] == sp and r["boxes"] and r["species"] == "Macaca mulatta"]
        non_zoo = [r for r in rhesus if r["source"] not in ("ZooC", "ZooD")]
        zoo = [r for r in rhesus if r["source"] in ("ZooC", "ZooD")]
        zoo.sort(key=lambda r: (
            len(r["boxes"]) <= 1,
            float(np.median([w * h for _, _, w, h in r["boxes"]])),
            r["uid"],
        ))
        keep_zoo = max(0, target_rhesus - len(non_zoo))
        for r in zoo[keep_zoo:]:
            drop_uids.add(r["uid"])
            dropped.append(dict(uid=r["uid"], split=sp, species=r["species"], source=r["source"], reason="species_proportion"))
        if len(non_zoo) > target_rhesus:
            excess_pool = [
                r for r in non_zoo
                if not r.get("site") and r.get("region") not in ("Pokhara vicinity", "Kaski search area", "Nepal")
            ]
            excess_pool.sort(key=lambda r: (
                len(r["boxes"]) > 1,
                -float(np.median([w * h for _, _, w, h in r["boxes"]])),
                r["uid"],
            ), reverse=True)
            for r in excess_pool[: max(0, len(non_zoo) - target_rhesus)]:
                drop_uids.add(r["uid"])
                dropped.append(dict(uid=r["uid"], split=sp, species=r["species"], source=r["source"], reason="species_proportion"))

        langurs = [r for r in rows if r["split"] == sp and r["boxes"] and r["species"].startswith("Semnopithecus ")]
        if len(langurs) > target_langur:
            buckets = defaultdict(list)
            for r in langurs:
                bkey = r.get("contributor") or r.get("group") or r["uid"]
                buckets[bkey].append(r)

            def bucket_rank(item):
                bkey, br = item
                sp_rank = min(
                    0 if r["species"] == "Semnopithecus schistaceus"
                    else 1 if r["species"] == "Semnopithecus hector"
                    else 2
                    for r in br
                )
                all_single = all(len(r["boxes"]) <= 1 for r in br)
                med_area = float(np.median([w * h for r in br for _, _, w, h in r["boxes"]]))
                return (sp_rank, all_single, med_area, bkey)

            def take_up_to(items, quota):
                chosen_keys = set()
                kept_n = 0
                for bkey, br in items:
                    if kept_n == 0 or (kept_n + len(br) <= quota) or (
                        abs((kept_n + len(br)) - quota) < abs(kept_n - quota)
                    ):
                        chosen_keys.add(bkey)
                        kept_n += len(br)
                    else:
                        break
                return chosen_keys, kept_n

            hector_items = sorted(
                [(k, v) for k, v in buckets.items() if any(r["species"] == "Semnopithecus hector" for r in v)],
                key=bucket_rank,
            )
            schist_items = sorted(
                [(k, v) for k, v in buckets.items() if k not in {hk for hk, _ in hector_items}],
                key=bucket_rank,
            )
            chosen = set()
            if hector_items and schist_items and target_langur >= 2:
                h_total = sum(len(v) for _, v in hector_items)
                h_quota = min(h_total, max(1, round(target_langur * 0.30)))
                h_keys, h_kept = take_up_to(hector_items, h_quota)
                chosen |= h_keys
                rem_quota = max(1, target_langur - h_kept)
                s_keys, _ = take_up_to(schist_items, rem_quota)
                chosen |= s_keys
            else:
                ordered = sorted(buckets.items(), key=bucket_rank)
                chosen, _ = take_up_to(ordered, target_langur)

            for bkey, br in buckets.items():
                if bkey not in chosen:
                    for r in br:
                        drop_uids.add(r["uid"])
                        dropped.append(dict(uid=r["uid"], split=sp, species=r["species"], source=r["source"], reason="species_proportion"))

    kept = [r for r in rows if r["uid"] not in drop_uids]
    return kept, dropped


def species_proportions(rows):
    pos = [r for r in rows if r["boxes"]]
    rhesus = sum(1 for r in pos if r["species"] == "Macaca mulatta")
    assamese = sum(1 for r in pos if r["species"] == "Macaca assamensis")
    langur = sum(1 for r in pos if r["species"].startswith("Semnopithecus "))
    tot = rhesus + assamese + langur
    pct = (
        dict(
            rhesus=round(100 * rhesus / tot, 2),
            assamese=round(100 * assamese / tot, 2),
            langur=round(100 * langur / tot, 2),
        )
        if tot
        else dict(rhesus=0.0, assamese=0.0, langur=0.0)
    )
    return dict(rhesus=rhesus, assamese=assamese, langur=langur, total=tot, pct=pct)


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
    default_rows = [r for r in rows if r["split"] != "research"]
    tv_rows = [r for r in rows if r["split"] in ("train", "valid")]
    return dict(all=metrics(rows), default=metrics(default_rows),
                splits={s:metrics([r for r in rows if r["split"]==s]) for s in SPLITS},
                crop_raiding_proportions={
                    "train": species_proportions([r for r in rows if r["split"] == "train"]),
                    "valid": species_proportions([r for r in rows if r["split"] == "valid"]),
                    "train_valid": species_proportions(tv_rows),
                    "test": species_proportions([r for r in rows if r["split"] == "test"]),
                    "default": species_proportions(default_rows),
                },
                sources={k:metrics(v) for k,v in sorted(sources.items())},
                cameras=Counter(r["context"] for r in sources["WCS"]),
                camera_locations=len({r["group"] for r in sources["WCS"]}),
                video_clips=len({r["group"] for r in sources["PriMAT"]}),
                observations=Counter(r["region"] for r in sources["observation"]))


def build(dest):
    if dest.exists():
        raise FileExistsError(f"Keep the existing release intact. Archive {dest} first.")
    rows = [*original(BASE), *stills(), *videos(), *expansion()]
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
    print("Keeping",len(rows),"after dedup; excluding",len(dropped),"similar images",flush=True)
    rows, prop_dropped = balance_species(rows)
    validate(rows)
    print("Keeping",len(rows),"after crop-raiding proportion balance; dropped",len(prop_dropped),flush=True)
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
    (dest/"duplicates.json").write_text(json.dumps({"similar": dropped, "species_balance": prop_dropped},indent=2)+"\n")
    (dest/"eda.json").write_text(json.dumps(summary(rows),indent=2)+"\n")
    (dest/"data.yaml").write_text(CONFIG)
    (dest/"NOTICE.txt").write_text(NOTICE)


def verify(dest):
    rows = list(records(dest/"manifest.jsonl"))
    validate(rows)
    config = CONFIG
    if any(r.get("release") == 6 for r in rows):
        import training_mix
        config = training_mix.CONFIG
        if (dest/"train.txt").read_text(encoding="utf8") != training_mix.training_text(rows):
            raise ValueError("Training selection mismatch")
    if not rows or dedup(rows)[1] or read(dest/"eda.json")!=summary(rows) or (dest/"data.yaml").read_text()!=config:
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
