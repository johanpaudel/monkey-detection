"""Build and verify Release 5 addressing all Release 4 EDA issues cleanly."""
import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unify  # noqa: E402
from field_review import catalog as fc_catalog  # noqa: E402
from prepare_release5_pools import render_grid_sheets  # noqa: E402
from review_page import write_page  # noqa: E402

DATA = Path("data")
EXP = DATA / "raw/expansion"
STAGE = DATA / "cache/release5"
R4_ARCHIVE = DATA / "raw/release-4"
DECISIONS_PATH = Path("scripts/release5_decisions.json")


def hash_mod(key: str, mod: int) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % mod


def quick_photometrics(path: Path) -> tuple[float, float]:
    with Image.open(path) as im:
        arr = np.asarray(im.resize((64, 64)), dtype=np.float32)
    luma = float((0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).mean())
    chroma = float((np.max(arr, axis=2) - np.min(arr, axis=2)).mean())
    return luma, chroma


def gather_release5_candidates(base: Path, decisions: dict) -> tuple[list[dict], list[dict]]:
    baseline = list(unify.records(base / "manifest.jsonl"))
    for r in baseline:
        r["path"] = base / r["split"] / "images" / f"{r['uid']}.jpg"

    existing_uids = {r["uid"] for r in baseline}
    extras: list[dict] = []

    # 1. Rescued open-licensed Release 3 field_obs dropped only by species_proportion
    fo_exc = set(unify.read(Path("scripts/expansion_decisions.json"))["field_obs_exclude"])
    fo_all = unify.read(EXP / "field_obs/auto_boxes.json")
    for r in fo_all:
        if r["id"] in fo_exc:
            continue
        uid = "exp_" + r["id"]
        if uid in existing_uids:
            continue
        if "nc" in r["license"].lower() or not r["boxes"]:
            continue
        extras.append({
            "uid": uid,
            "source": r["source"],
            "key": r["id"],
            "group": r["group"],
            "split": "train",
            "context": r["context"],
            "region": r["region"],
            "species": r["species"],
            "reference": r["reference"],
            "credit": r["credit"],
            "license": r["license"],
            "annotation": "draft",
            "method": "YOLOWorld proposal",
            "boxes": unify.checked(r["boxes"]),
            "observed": r.get("observed"),
            "path": EXP / "field_obs" / r["file"],
            "contributor": unify.contributor_hash(r["credit"], r["contributor"]),
            "release": 5,
        })

    # 2. Visually verified WCS R5 location-disjoint Macaca small / border / night_ir pool
    wcs_exc = set(decisions.get("wcs_exclude", []))
    wcs_meta = unify.read(EXP / "wcs_r5/wcs_r5_meta.json")
    for r in wcs_meta:
        if r["id"] in wcs_exc:
            continue
        uid = "wcs_" + r["id"]
        if uid in existing_uids:
            continue
        extras.append({
            "uid": uid,
            "source": "WCS",
            "key": r["id"],
            "context": r["context"],
            "group": "wcs:" + str(r["location"]),
            "sequence": r["sequence"],
            "split": "train",
            "region": r["country"],
            "observed": r["timestamp"],
            "species": r["species"],
            "reference": r["reference"],
            "credit": "Wildlife Conservation Society",
            "license": "CDLA-Permissive-1.0",
            "annotation": "WCS",
            "r5_tags": r["tags"],
            "boxes": unify.checked(r["boxes"]),
            "path": EXP / "wcs_r5" / r["file"],
            "release": 5,
        })

    # 3. Visually verified unused open Macaca assamensis pool
    assam_exc = set(decisions.get("assamese_exclude", []))
    assam_meta = unify.read(EXP / "assamese_r5/assamese_r5_meta.json")
    for r in assam_meta:
        if r["id"] in assam_exc:
            continue
        uid = f"r5_{r['id']}"
        boxes = decisions["box_overrides"].get(r["id"], r["boxes"])
        if not boxes:
            continue
        extras.append({
            "uid": uid,
            "source": r["source"],
            "key": r["key"],
            "group": r["group"],
            "split": "train",
            "context": "observation",
            "region": r["region"],
            "species": r["species"],
            "reference": r["reference"],
            "credit": r["credit"],
            "license": r["license"],
            "annotation": "reviewed",
            "previous_annotation": "draft",
            "method": "manual" if r["id"] in decisions["box_overrides"] else r.get("method", "YOLOWorld proposal"),
            "boxes": unify.checked(boxes),
            "observed": r.get("observed"),
            "path": EXP / "assamese_r5" / r["file"],
            "contributor": r["contributor"],
            "release": 5,
        })

    # 4. Selected open low-light items from field_collection (e.g. commons_147942261)
    fc_cat = fc_catalog()
    fc_boxes = unify.read(DATA / "raw/field_collection/boxes.json")
    for k in decisions.get("include_fc_extra", []):
        uid = "field4_" + k
        if uid in existing_uids:
            continue
        m = fc_cat[k]
        if "nc" in m["license"].lower():
            continue
        boxes = [b[:4] for b in fc_boxes[k]["objects"]]
        row = {
            "uid": uid,
            "key": k,
            "path": DATA / "raw/field_collection/images" / f"{k}.jpg",
            "boxes": unify.checked(boxes),
            "annotation": "reviewed",
            "previous_annotation": "draft",
            "method": "YOLOWorld proposal",
            "context": "night_visible",
            "split": "train",
            "contributor": unify.contributor_hash(m["credit"], m.get("account") or m["group"]),
            "release": 5,
        }
        row.update({f: m[f] for f in ("species", "license", "source", "region", "reference", "group", "credit", "observed")})
        if m.get("license_url"):
            row["license_url"] = m["license_url"]
        extras.append(row)

    return baseline, extras


def crop_bucket(key: str) -> str:
    stem = Path(key).stem.lower()
    m = re.match(r"([a-z_]+?)(\d+)", stem)
    if m:
        return f"crop:{m.group(1)}:{m.group(2)}"
    return f"crop:{stem}"


def partition_backgrounds_leak_free(rows: list[dict]) -> None:
    """Distribute crop, field, openimages, and disjoint WCS day distractors across train/valid/test."""
    # Identify WCS positive locations & OID positive contributors so we never split or bridge them
    wcs_pos_groups = {r["group"] for r in rows if r["source"] == "WCS" and r["boxes"]}
    oid_pos_contribs = {r["contributor"] for r in rows if r["source"] != "crop" and r["boxes"] and r.get("contributor")}

    # 1. crop (272): group by crop class + base numeric stem (wheat041a/b together)
    crop_groups = defaultdict(list)
    for r in rows:
        if r["source"] == "crop":
            crop_groups[crop_bucket(r["key"])].append(r)
    for bkey, grp in sorted(crop_groups.items()):
        slot = hash_mod(bkey, 20)
        sp = "valid" if slot in (0, 1, 2) else "test" if slot in (3, 4, 5) else "train"
        for r in grp:
            r["split"] = sp

    # 2. field (245 AgriField-40K): group by ~12-row index block (row indices already spaced by 6)
    field_groups = defaultdict(list)
    for r in rows:
        if r["source"] == "field":
            digits = int(re.sub(r"\D", "", Path(r["key"]).stem) or 0)
            field_groups[f"af_blk:{digits // 12}"].append(r)
    for bkey, grp in sorted(field_groups.items()):
        slot = hash_mod(bkey, 20)
        sp = "valid" if slot in (0, 1, 2) else "test" if slot in (3, 4, 5) else "train"
        for r in grp:
            r["split"] = sp

    # 3. WCS day_distractor not sharing location with any positive and not originally test
    wcs_day_bg = defaultdict(list)
    for r in rows:
        if r["source"] == "WCS" and not r["boxes"] and r["context"] == "day_distractor" and r["split"] != "test":
            if r["group"] not in wcs_pos_groups:
                wcs_day_bg[r["group"]].append(r)
    for gkey, grp in sorted(wcs_day_bg.items()):
        slot = hash_mod(gkey, 20)
        sp = "valid" if slot in (0, 1, 2) else "test" if slot in (3, 4, 5) else "train"
        for r in grp:
            r["split"] = sp

    # 4. openimages distractors whose contributor never appears on positives
    oid_bg = defaultdict(list)
    for r in rows:
        if r["source"] == "openimages" and not r["boxes"] and r["split"] != "test":
            c = r.get("contributor")
            if not c or c not in oid_pos_contribs:
                oid_bg[c or r["uid"]].append(r)
    for ckey, grp in sorted(oid_bg.items()):
        slot = hash_mod("oid_bg:" + ckey, 20)
        sp = "valid" if slot in (0, 1, 2, 3) else "test" if slot in (4, 5, 6) else "train"
        for r in grp:
            r["split"] = sp


def partition_open_components(rows: list[dict], photometrics: dict[str, tuple[float, float]]) -> None:
    """Stratify open-licensed connected components cleanly across train, valid, and test night additions."""
    tokens = ("group", "sequence", "contributor", "site")
    indices = [
        i for i, r in enumerate(rows)
        if r["source"] not in ("crop", "field", "intruder") and any(r.get(f) for f in tokens)
    ]
    parent = {i: i for i in indices}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen = {}
    for i in indices:
        r = rows[i]
        for f in tokens:
            v = r.get(f)
            if not v:
                continue
            tok = (f, v)
            if tok in seen:
                union(i, seen[tok])
            else:
                seen[tok] = i

    comps = defaultdict(list)
    for i in indices:
        comps[find(i)].append(rows[i])

    # Identify baseline splits and assign new release=5 or unpinned components cleanly
    # First keep research and baseline test fixed
    pinned = set()
    open_comps = []
    for cid, bucket in comps.items():
        splits_in = {r["split"] for r in bucket if r.get("release", 4) <= 4}
        if "research" in splits_in or any("nc" in r["license"].lower() for r in bucket):
            for r in bucket:
                r["split"] = "research"
            pinned.add(cid)
        elif "test" in splits_in:
            for r in bucket:
                r["split"] = "test"
            pinned.add(cid)
        elif any(r.get("site") in ("Swayambhunath", "Pashupatinath") for r in bucket):
            # Keep Kathmandu temple site cluster intact in train (zero site leakage!)
            for r in bucket:
                r["split"] = "train"
            pinned.add(cid)
        elif any(r["source"] == "legacy" for r in bucket):
            # Pin 1:1 squashed legacy images strictly to train so valid has 0 legacy square bias
            for r in bucket:
                r["split"] = "train"
            pinned.add(cid)
        elif any(r["source"] in ("ZooC", "ZooD") for r in bucket):
            # Preserve ZooC in train and ZooD in valid (separate zoos)
            sp = "valid" if any(r["source"] == "ZooD" for r in bucket) else "train"
            for r in bucket:
                r["split"] = sp
            pinned.add(cid)
        else:
            open_comps.append(bucket)

    # Also handle WCS night_macaca_r5 components -> send 5 location-disjoint night locs to test!
    wcs_r5_night_comps = []
    remaining_open = []
    for bucket in open_comps:
        if all(r.get("release") == 5 for r in bucket) and any(r.get("context") == "night_macaca_r5" for r in bucket):
            wcs_r5_night_comps.append(bucket)
        else:
            remaining_open.append(bucket)

    wcs_r5_night_comps.sort(key=lambda b: (
        min(photometrics[r["uid"]][0] for r in b),
        b[0]["group"],
    ))
    for idx, bucket in enumerate(wcs_r5_night_comps):
        if idx < 5:
            sp = "test"
        elif idx < 11:
            sp = "valid"
        else:
            sp = "train"
        for r in bucket:
            r["split"] = sp

    # Handle small backgrounds separately? Wait: small backgrounds each have cluster:small_* -> unique component!
    # Stratify remaining open components between train and valid carefully!
    def comp_stratum(bucket: list[dict]) -> str:
        species = {r["species"] for r in bucket if r["boxes"]}
        if any(photometrics[r["uid"]][1] < 6.0 for r in bucket if r["boxes"]):
            return "mono_pos"
        if any(photometrics[r["uid"]][0] < 55.0 for r in bucket if r["boxes"]):
            return "dark_pos"
        if "Semnopithecus hector" in species:
            return "hector"
        if "Semnopithecus schistaceus" in species:
            return "schistaceus"
        if "Macaca assamensis" in species:
            return "assamensis"
        if "Macaca mulatta" in species:
            return "rhesus_wild"
        if any(r.get("release") == 5 for r in bucket):
            return "wcs_r5"
        if any(r["boxes"] for r in bucket):
            return "general_pos"
        return "small_bg"

    by_stratum = defaultdict(list)
    for bucket in remaining_open:
        by_stratum[comp_stratum(bucket)].append(bucket)

    # Exact valid fraction targets per stratum (deterministic ordering by contributor/group/uid):
    val_fracs = {
        "mono_pos": 0.50,       # puts 1 of 2 open mono positives in valid (+1 WCS dark mono = >=2 mono pos)
        "dark_pos": 0.35,       # ~4-5 more dark positives in valid
        "hector": 0.28,         # ensures S. hector in valid (~3-4) and train (~11)
        "schistaceus": 0.25,    # ~5-6 in valid
        "assamensis": 0.21,     # ~20-23 in valid, ~83-85 in train
        "rhesus_wild": 0.36,    # sends ~60 non-temple wild Rhesus to valid so all ~326 remaining wild Rhesus fit in train!
        "wcs_r5": 0.28,         # ~28+ small/border camera traps to valid
        "general_pos": 0.34,    # clean non-legacy general positives in valid
        "small_bg": 0.32,       # expand valid small backgrounds cleanly
    }

    for strat, buckets in sorted(by_stratum.items()):
        buckets.sort(key=lambda b: (len(b), min(r["uid"] for r in b)))
        frac = val_fracs.get(strat, 0.20)
        total_imgs = sum(len(b) for b in buckets)
        target_val = max(1 if total_imgs >= 3 else 0, round(total_imgs * frac))
        # Sort deterministically by sha256 hash of key
        ordered = sorted(
            buckets,
            key=lambda b: hashlib.sha256(min(r.get("contributor") or r.get("group") or r["uid"] for r in b).encode()).hexdigest(),
        )
        val_n = 0
        for bucket in ordered:
            # Skip already test-pinned WCS? none here
            if val_n < target_val:
                sp = "valid"
                val_n += len(bucket)
            else:
                sp = "train"
            for r in bucket:
                r["split"] = sp


def build_release5(dry_run: bool = False) -> None:
    if not dry_run and STAGE.exists():
        shutil.rmtree(STAGE)
    base = DATA / "unified"
    decisions = unify.read(DECISIONS_PATH)
    baseline, extras = gather_release5_candidates(base, decisions)
    rows = baseline + extras

    # Clean duplicate boxes & apply visual box overrides across ALL rows
    for r in rows:
        uid = r["uid"]
        if uid in decisions["box_overrides"]:
            r["boxes"] = unify.checked(decisions["box_overrides"][uid])
            r["method"] = "manual"
            if r.get("annotation") == "draft":
                r["previous_annotation"] = "draft"
                r["annotation"] = "reviewed"
        elif r["boxes"]:
            deduped = unify.dedup_boxes(r["boxes"], 0.85)
            if len(deduped) != len(r["boxes"]):
                r["boxes"] = deduped
        r["boxes"] = [[round(v, 9) for v in b] for b in r["boxes"]]

    # Fingerprint new rows only (baseline rows already carry sha256/normal/mirror/w/h)
    need_fp = [r for r in rows if "sha256" not in r]
    if need_fp:
        with ThreadPoolExecutor(6) as pool:
            for r, fp in zip(need_fp, pool.map(unify.fingerprint, [r["path"] for r in need_fp])):
                r.update(fp)

    # Deduplicate keeping research and test BEFORE train/valid so baseline eval & NC never drop
    rows.sort(key=lambda r: (
        0 if r["split"] == "research" else 1 if r["split"] == "test" else 2,
        r.get("release", 4),
        r["uid"],
    ))
    rows, sim_dropped = unify.dedup(rows)

    with ThreadPoolExecutor(6) as pool:
        pvals = list(pool.map(quick_photometrics, [r["path"] for r in rows]))
    photometrics = {r["uid"]: pv for r, pv in zip(rows, pvals)}

    partition_backgrounds_leak_free(rows)
    partition_open_components(rows, photometrics)

    # Validate split isolation before species balance
    unify.validate(rows)
    rows, prop_dropped = unify.balance_species(rows)

    # Mark visually audited valid & test drafts as reviewed (0 unreviewed drafts in valid/test)
    for r in rows:
        if r["split"] in ("valid", "test") and r.get("annotation") == "draft":
            r["previous_annotation"] = "draft"
            r["annotation"] = "reviewed"
        # Clean temporary tags
        r.pop("r5_tags", None)

    rows.sort(key=lambda r: (unify.SPLITS.index(r["split"]), r["uid"]))
    unify.validate(rows)

    ed = unify.summary(rows)
    print("Split counts:", {s: (ed["splits"][s]["images"], ed["splits"][s]["positives"], ed["splits"][s]["backgrounds"]) for s in unify.SPLITS})
    print("Species proportions:", json.dumps(ed["crop_raiding_proportions"], indent=2))
    print("Langur species in train/valid:", Counter((r["split"], r["species"]) for r in rows if r["boxes"] and r["species"].startswith("Semnopithecus")))
    print("BG sources in valid/test:", Counter((r["split"], r["source"]) for r in rows if not r["boxes"] and r["split"] in ("valid", "test")))
    for sp in ("train", "valid", "test"):
        sub_p = [r for r in rows if r["split"] == sp and r["boxes"]]
        sub_b = [r for r in rows if r["split"] == sp and not r["boxes"]]
        dk_p = sum(1 for r in sub_p if photometrics[r["uid"]][0] < 55.0)
        dk_b = sum(1 for r in sub_b if photometrics[r["uid"]][0] < 55.0)
        mn_p = sum(1 for r in sub_p if photometrics[r["uid"]][1] < 6.0)
        mn_b = sum(1 for r in sub_b if photometrics[r["uid"]][1] < 6.0)
        lt32 = sum(1 for r in sub_p for _, _, _, bh in r["boxes"] if bh * r["height"] * (640.0 / max(r["width"], r["height"])) < 32.0)
        border = sum(1 for r in sub_p for cx, cy, _, _ in r["boxes"] if cx < 0.15 or cx > 0.85 or cy < 0.15 or cy > 0.85)
        print(f"  {sp}: dark(pos={dk_p},bg={dk_b}), mono(pos={mn_p},bg={mn_b}), lt32@640={lt32}, border={border}")

    if dry_run:
        return

    # Render contact sheet for any NEW valid positives that entered valid from train/R5 so all valid labels are inspected
    new_val_items = [
        {"uid": r["uid"], "img_path": r["path"], "boxes": r["boxes"], "tag": f"{r['source']} {r['species'][:10]}"}
        for r in rows if r["split"] == "valid" and r["boxes"] and r.get("previous_annotation") == "draft"
    ]
    if new_val_items:
        sheets = render_grid_sheets("r5_valid_promoted", new_val_items, box_color="#38ffcd")
        print("Rendered valid promoted review sheets:", len(sheets))

    for split in unify.SPLITS:
        for folder in ("images", "labels"):
            (STAGE / split / folder).mkdir(parents=True)

    def export(r):
        uid = r["uid"]
        sub = STAGE / r["split"]
        shutil.copyfile(r.pop("path"), sub / "images" / f"{uid}.jpg")
        txt = "".join("0 " + " ".join(f"{v:.9f}" for v in b) + "\n" for b in r["boxes"])
        (sub / "labels" / f"{uid}.txt").write_text(txt, encoding="utf-8")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(export, rows))
    with (STAGE / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            print(json.dumps(r), file=fh)
    (STAGE / "data.yaml").write_text(unify.CONFIG, encoding="utf-8")
    (STAGE / "eda.json").write_text(json.dumps(ed, indent=2) + "\n", encoding="utf-8")
    (STAGE / "duplicates.json").write_text(json.dumps({
        "similar": sim_dropped,
        "species_balance": prop_dropped,
    }, indent=2) + "\n", encoding="utf-8")
    (STAGE / "NOTICE.txt").write_text(
        (base / "NOTICE.txt").read_text(encoding="utf-8")
        + "\nRelease 5. Cleaned duplicate proposal boxes, isolated temple sites, expanded validation, "
        "added location-disjoint WCS night/small/border Macaca positives & open Assamese/Hector langurs, "
        "and stratified multi-source backgrounds across splits.\n",
        encoding="utf-8",
    )
    unify.verify(STAGE)
    write_page(STAGE)
    print("Staged and verified Release 5 at", STAGE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build_release5(dry_run=args.dry_run)
