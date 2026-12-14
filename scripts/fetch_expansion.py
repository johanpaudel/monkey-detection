"""Download five reviewed-ready public dataset supplements under data/raw/expansion/."""
import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image, ImageOps, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_sources as fs  # noqa: E402

DATA = Path("data")
OUT = DATA / "raw/expansion"
R2_MANIFEST = DATA / "raw/release-2/manifest.jsonl"
UA = "PokharaMonkeyDatasetAudit/1.0 (municipal research)"
RESIZE = Image.Resampling.LANCZOS

OID_BASE = "https://storage.googleapis.com/openimages/"
OID_ROT_BASE = "https://storage.googleapis.com/openimages/2018_04/"
OID_IMG_BASE = "https://s3.amazonaws.com/open-images-dataset/"

DISTRACTOR_MIDS = {
    "/m/01xq0k1": "cattle",
    "/m/03fwl": "goat",
    "/m/07bgp": "sheep",
    "/m/0bt9lr": "dog",
    "/m/01yrx": "cat",
    "/m/015p6": "bird",
    "/m/01g317": "person",
    "/m/03jm5": "house",
    "/m/04m6gz": "porch",
    "/m/0cgh4": "building",
    "/m/04_sv": "motorcycle",
}


def http_get(url: str, timeout: int = 45, headers: dict | None = None) -> bytes:
    hdrs = {"User-Agent": UA}
    if headers:
        hdrs.update(headers)
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=hdrs), timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed {url}")


def http_json(url: str, timeout: int = 45) -> dict:
    return json.loads(http_get(url, timeout=timeout).decode("utf-8"))


def save_clean_rgb(raw: bytes, dest: Path, *, require_exif1: bool = False) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            if require_exif1 and im.getexif().get(274, 1) != 1:
                return None
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1600, 1600), RESIZE)
            w, h = im.size
            if min(w, h) < 160:
                return None
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, quality=94)
            return w, h
    except Exception:
        return None


def existing_r2_keys() -> tuple[set[str], set[str], set[str]]:
    """Return (intruder_ids, wcs_ids, wcs_test_val_locs) from Release 2."""
    intruder_ids: set[str] = set()
    wcs_ids: set[str] = set()
    wcs_holdout_locs: set[str] = set()
    if R2_MANIFEST.exists():
        with R2_MANIFEST.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["source"] == "intruder":
                    intruder_ids.add(Path(r["key"]).stem)
                elif r["source"] == "WCS":
                    wcs_ids.add(r["key"])
                    if r["split"] in ("test", "valid"):
                        wcs_holdout_locs.add(r["group"])
    kyoto_csv = DATA / "raw/kyoto/annotations.csv"
    kyoto_oid_ids: set[str] = set()
    if kyoto_csv.exists():
        with kyoto_csv.open(encoding="utf-8", newline="") as fh:
            rd = csv.reader(fh)
            next(rd, None)
            for row in rd:
                name = row[0]
                if not name.startswith(("PRI_", "ZooA_", "ZooB_", "ZooC_", "ZooD_")):
                    kyoto_oid_ids.add(Path(name).stem)
    return intruder_ids, kyoto_oid_ids, (wcs_ids, wcs_holdout_locs)


def fetch_openimages(intruder_ids: set[str], kyoto_oid_ids: set[str]) -> dict:
    root = OUT / "openimages"
    csv_dir = root / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    csv_urls = {
        "classes.csv": OID_BASE + "v5/class-descriptions-boxable.csv",
        "val_bbox.csv": OID_BASE + "v5/validation-annotations-bbox.csv",
        "test_bbox.csv": OID_BASE + "v5/test-annotations-bbox.csv",
        "val_human.csv": OID_BASE + "v5/validation-annotations-human-imagelabels-boxable.csv",
        "test_human.csv": OID_BASE + "v5/test-annotations-human-imagelabels-boxable.csv",
        "val_rot.csv": OID_ROT_BASE + "validation/validation-images-with-rotation.csv",
        "test_rot.csv": OID_ROT_BASE + "test/test-images-with-rotation.csv",
    }
    for fname, url in csv_urls.items():
        p = csv_dir / fname
        if not p.exists():
            print("Fetching OID CSV:", fname, flush=True)
            p.write_bytes(http_get(url, timeout=90))

    primate_mids = {"/m/08pbxl"}
    with (csv_dir / "classes.csv").open(encoding="utf-8", newline="") as fh:
        for mid, cname in csv.reader(fh):
            if any(k in cname.lower() for k in ("monkey", "primate", "ape", "baboon", "lemur", "chimpanzee", "gorilla")):
                primate_mids.add(mid)

    excluded = intruder_ids | kyoto_oid_ids
    records = []

    for split_name, rot_file, human_file, bbox_file in [
        ("validation", "val_rot.csv", "val_human.csv", "val_bbox.csv"),
        ("test", "test_rot.csv", "test_human.csv", "test_bbox.csv"),
    ]:
        img_meta = {}
        with (csv_dir / rot_file).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["ImageID"] in excluded:
                    continue
                rot = (row.get("Rotation") or "").strip()
                if rot not in ("", "0", "0.0"):
                    continue
                img_meta[row["ImageID"]] = {
                    "credit": row.get("Author") or "Open Images contributor",
                    "reference": row.get("OriginalLandingURL") or row.get("OriginalURL") or "",
                    "license": "CC BY 2.0",
                }

        cert_no_monkey = set()
        has_primate_label = set()
        with (csv_dir / human_file).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                iid, mid, conf = row["ImageID"], row["LabelName"], row["Confidence"]
                if mid in primate_mids:
                    if conf != "0":
                        has_primate_label.add(iid)
                    elif mid == "/m/08pbxl" and conf == "0":
                        cert_no_monkey.add(iid)

        monkey_boxes = defaultdict(list)
        monkey_bad = set()
        distractor_boxes = defaultdict(set)
        with (csv_dir / bbox_file).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                iid, mid = row["ImageID"], row["LabelName"]
                if iid not in img_meta:
                    continue
                if mid in primate_mids:
                    has_primate_label.add(iid)
                if mid == "/m/08pbxl":
                    if row["IsDepiction"] != "0" or row["IsInside"] != "0" or row["IsGroupOf"] != "0":
                        monkey_bad.add(iid)
                    else:
                        x1, x2, y1, y2 = map(float, (row["XMin"], row["XMax"], row["YMin"], row["YMax"]))
                        if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                            monkey_boxes[iid].append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
                elif mid in DISTRACTOR_MIDS and row["IsDepiction"] == "0":
                    distractor_boxes[iid].add(DISTRACTOR_MIDS[mid])

        # Positive candidates
        pos_cands = []
        for iid, boxes in monkey_boxes.items():
            if iid in monkey_bad or not boxes:
                continue
            max_area = max(b[2] * b[3] for b in boxes)
            if max_area > 0.65:
                continue
            pos_cands.append((-(min(len(boxes), 3)), max_area, iid, boxes))
        pos_cands.sort()
        for _, _, iid, boxes in pos_cands[:90]:
            records.append({
                "id": f"oid_{iid}",
                "image_id": iid,
                "oid_split": split_name,
                "kind": "oid_pos",
                "boxes": boxes,
                "context": "openimages_monkey",
                **img_meta[iid],
            })

        # Certified Monkey=0 hard negatives
        neg_zero = [iid for iid in sorted(cert_no_monkey - has_primate_label) if iid in img_meta]
        for iid in neg_zero:
            tags = sorted(distractor_boxes.get(iid, []))
            records.append({
                "id": f"oid_{iid}",
                "image_id": iid,
                "oid_split": split_name,
                "kind": "oid_neg",
                "boxes": [],
                "context": "certified_no_monkey_" + ("+".join(tags[:2]) if tags else "scene"),
                **img_meta[iid],
            })

        # Distractor-boxed primate-free hard negatives (prioritize livestock/dogs/birds/buildings)
        priority_order = ["goat", "cattle", "sheep", "dog", "bird", "porch", "house", "cat", "motorcycle", "building", "person"]
        per_tag = defaultdict(list)
        used_neg = set(neg_zero)
        for iid, tags in sorted(distractor_boxes.items()):
            if iid in used_neg or iid in has_primate_label or iid not in img_meta:
                continue
            for t in priority_order:
                if t in tags:
                    per_tag[t].append((iid, sorted(tags)))
                    break
        extra_neg = []
        for t in priority_order:
            extra_neg.extend(per_tag[t][:15])
        for iid, tags in extra_neg[:95]:
            records.append({
                "id": f"oid_{iid}",
                "image_id": iid,
                "oid_split": split_name,
                "kind": "oid_neg",
                "boxes": [],
                "context": "distractor_" + "+".join(tags[:2]),
                **img_meta[iid],
            })

    def dl(rec):
        dest = root / rec["kind"] / (rec["image_id"] + ".jpg")
        if dest.exists():
            with Image.open(dest) as im:
                rec["width"], rec["height"] = im.size
            rec["file"] = dest.relative_to(root).as_posix()
            return rec
        url = f"{OID_IMG_BASE}{rec['oid_split']}/{rec['image_id']}.jpg"
        try:
            raw = http_get(url, timeout=30)
            sz = save_clean_rgb(raw, dest, require_exif1=True)
            if sz:
                rec["width"], rec["height"] = sz
                rec["file"] = dest.relative_to(root).as_posix()
                return rec
        except Exception as exc:
            print("OID skip:", rec["image_id"], str(exc)[:60], flush=True)
        return None

    print(f"Downloading {len(records)} Open Images V5 candidates...", flush=True)
    with ThreadPoolExecutor(6) as pool:
        kept = [r for r in pool.map(dl, records) if r is not None]
    (root / "oid_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    pos_n = sum(1 for r in kept if r["kind"] == "oid_pos")
    neg_n = sum(1 for r in kept if r["kind"] == "oid_neg")
    print(f"OpenImages ready: {pos_n} positives, {neg_n} hard negatives", flush=True)
    return {"oid_pos": pos_n, "oid_neg": neg_n}


def fetch_kyoto_oid(intruder_ids: set[str], oid_used_ids: set[str]) -> dict:
    root = OUT / "kyoto_oid"
    root.mkdir(parents=True, exist_ok=True)
    k_files = {f.filename: f for f in fs.index("kyoto")}
    info_path = root / "info_openimagesdataset.csv"
    if not info_path.exists():
        info_f = k_files["v1/info_openimagesdataset.csv"]
        raw = http_get(
            fs.KYOTO,
            timeout=45,
            headers={"Range": f"bytes={info_f.header_offset}-{info_f.header_offset+info_f.compress_size+255}"},
        )
        info_path.write_bytes(fs.member(info_f, raw, 0))

    credits = {}
    with info_path.open(encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            credits[row["ImageID"]] = row

    excluded = intruder_ids | oid_used_ids
    keywords = ("nepal", "kathmandu", "swayambhu", "india", "rhesus", "mulatta", "assam", "temple", "roof", "street", "farm")
    cands = []
    with (DATA / "raw/kyoto/annotations.csv").open(encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for fname, _, masks_txt in rd:
            if fname.startswith(("PRI_", "ZooA_", "ZooB_", "ZooC_", "ZooD_")):
                continue
            iid = Path(fname).stem
            if iid in excluded:
                continue
            zentry = k_files.get("v1/images/" + fname)
            if not zentry or zentry.compress_size > 3_500_000:
                continue
            ind = json.loads(masks_txt)
            polys = []
            for person in ind:
                pts = [p for seg in person for p in seg["segment"]]
                if not pts:
                    polys = []
                    break
                xs, ys = zip(*pts)
                polys.append((min(xs), min(ys), max(xs), max(ys)))
            if not polys:
                continue
            meta = credits.get(iid, {})
            blob = (meta.get("Title", "") + " " + meta.get("OriginalLandingURL", "")).lower()
            kw_hit = any(k in blob for k in keywords)
            score = (0 if kw_hit else 1, -(min(len(polys), 4)), zentry.compress_size)
            cands.append((score, fname, iid, polys, zentry, meta, kw_hit))

    cands.sort(key=lambda x: x[0])
    chosen = cands[:180]

    def dl(item):
        _, fname, iid, polys, zentry, meta, kw_hit = item
        dest = root / "images" / fname
        if not dest.exists():
            try:
                raw_part = http_get(
                    fs.KYOTO,
                    timeout=55,
                    headers={"Range": f"bytes={zentry.header_offset}-{zentry.header_offset+zentry.compress_size+255}"},
                )
                jpg_bytes = fs.member(zentry, raw_part, 0)
            except Exception as exc:
                print("Kyoto OID skip:", fname, str(exc)[:60], flush=True)
                return None
        else:
            jpg_bytes = dest.read_bytes()

        try:
            with Image.open(io.BytesIO(jpg_bytes)) as im:
                im.load()
                if im.getexif().get(274, 1) != 1:
                    return None
                nw, nh = im.size
                boxes = []
                for l, t, r, b in polys:
                    l = max(0.0, min(float(nw), l))
                    r = max(0.0, min(float(nw), r))
                    t = max(0.0, min(float(nh), t))
                    b = max(0.0, min(float(nh), b))
                    bw, bh = (r - l) / nw, (b - t) / nh
                    if bw * nw < 3 or bh * nh < 3 or bw <= 0 or bh <= 0:
                        return None
                    boxes.append([(l + r) / (2 * nw), (t + b) / (2 * nh), bw, bh])
                if any(b[2] * b[3] > 0.65 for b in boxes):
                    return None
                im = im.convert("RGB")
                im.thumbnail((1600, 1600), RESIZE)
                w, h = im.size
                if min(w, h) < 200:
                    return None
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    im.save(dest, quality=94)
        except Exception:
            return None

        return {
            "id": f"kyotooid_{iid}",
            "image_id": iid,
            "file": dest.relative_to(root).as_posix(),
            "boxes": boxes,
            "width": w,
            "height": h,
            "kw_hit": kw_hit,
            "credit": meta.get("Author") or "MacaquePose / Open Images contributor",
            "reference": meta.get("OriginalLandingURL") or meta.get("OriginalURL") or "https://www.pri.kyoto-u.ac.jp/datasets/macaquepose/index.html",
            "license": meta.get("License") or "CC BY 2.0",
        }

    print(f"Downloading {len(chosen)} MacaquePose OpenImages in-the-wild candidates...", flush=True)
    with ThreadPoolExecutor(5) as pool:
        kept = [r for r in pool.map(dl, chosen) if r is not None]
    (root / "kyoto_oid_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    print(f"Kyoto OID ready: {len(kept)} images", flush=True)
    return {"kyoto_oid": len(kept)}


def existing_obs_ids() -> tuple[set[str], set[str]]:
    photo_ids = set()
    obs_uris = set()
    for p in [
        DATA / "review/nepal/credits.json",
        DATA / "review/farms/credits.json",
        DATA / "raw/conservation/nepal/credits.json",
    ]:
        if not p.exists():
            continue
        obj = json.loads(p.read_bytes())
        if isinstance(obj, dict):
            for k, v in obj.items():
                photo_ids.add(str(k))
                if v.get("source"):
                    obs_uris.add(v["source"].rstrip("/"))
        else:
            for v in obj:
                photo_ids.add(Path(v["file"]).stem)
                if v.get("source"):
                    obs_uris.add(v["source"].rstrip("/"))
    return photo_ids, obs_uris


def commons_category_files(category: str, species: str, seen_urls: set[str], limit: int = 120) -> list[dict]:
    u = (
        "https://commons.wikimedia.org/w/api.php?action=query&generator=categorymembers"
        f"&gcmtitle={quote(category)}&gcmnamespace=6&gcmlimit={limit}"
        "&prop=imageinfo&iiprop=url|size|extmetadata&iiurlwidth=1600&format=json"
    )
    data = http_json(u, timeout=30)
    pages = data.get("query", {}).get("pages", {}).values()
    out = []
    for pg in pages:
        title = pg.get("title", "")
        low = title.lower()
        if not low.endswith((".jpg", ".jpeg", ".png")):
            continue
        if any(bad in low for bad in ("skull", "skeleton", "distribution", "map", "range", "drawing", "illustration", "stamp", "statue", "diagram")):
            continue
        infos = pg.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        ext = info.get("extmetadata") or {}
        lic = (ext.get("LicenseShortName", {}).get("value") or "").strip()
        lic_low = lic.lower()
        if not any(ok in lic_low for ok in ("cc0", "cc by", "cc-by", "public domain", "pd")):
            continue
        if "nc" in lic_low:
            continue
        dl_url = info.get("thumburl") or info.get("url")
        ref_url = info.get("descriptionurl") or ("https://commons.wikimedia.org/wiki/" + quote(title.replace(" ", "_")))
        if not dl_url or ref_url in seen_urls:
            continue
        seen_urls.add(ref_url)
        artist = (ext.get("Artist", {}).get("value") or "Wikimedia Commons contributor").strip()
        # Strip simple HTML tags from artist
        import re
        artist = re.sub(r"<[^>]+>", "", artist).strip()[:120] or "Wikimedia Commons contributor"
        pid = "wmc_" + hashlib.sha256(title.encode()).hexdigest()[:12]
        out.append({
            "id": pid,
            "source": "wikimedia",
            "species": species,
            "context": "wikimedia_field",
            "region": "Nepal" if "nepal" in category.lower() or "nepal" in low else "Range-wide",
            "url": dl_url,
            "reference": ref_url,
            "license": lic,
            "credit": artist,
            "group": ref_url,
            "contributor": hashlib.sha256(artist.casefold().encode()).hexdigest()[:20],
        })
    return out


def fetch_field_obs() -> dict:
    root = OUT / "field_obs"
    (root / "images").mkdir(parents=True, exist_ok=True)
    seen_pids, seen_uris = existing_obs_ids()
    seen_urls = set()
    cands = []

    def add_inat(url: str, species: str, region: str, context: str, cap: int, all_photos: bool = False):
        data = http_json(url, timeout=30)
        added = 0
        for row in data.get("results", []):
            if row.get("captive") or row.get("taxon", {}).get("name") != species:
                continue
            uri = (row.get("uri") or "").rstrip("/")
            if uri in seen_uris:
                continue
            user = (row.get("user") or {}).get("login") or str((row.get("user") or {}).get("id") or uri)
            photos = row.get("photos") or []
            picked_any = False
            for ph in photos:
                pid = str(ph["id"])
                lic = ph.get("license_code") or ""
                if pid in seen_pids or lic not in {"cc0", "cc-by", "cc-by-sa"}:
                    continue
                img_url = ph["url"].replace("/square.", "/large.")
                if not img_url.startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/", "https://static.inaturalist.org/photos/")):
                    continue
                seen_pids.add(pid)
                cands.append({
                    "id": f"inat_{pid}",
                    "source": "observation",
                    "species": species,
                    "context": context,
                    "region": region,
                    "url": img_url,
                    "reference": uri,
                    "license": lic,
                    "credit": ph.get("attribution") or user,
                    "group": f"inat:{row['id']}",
                    "contributor": hashlib.sha256(user.casefold().encode()).hexdigest()[:20],
                    "observed": row.get("observed_on"),
                })
                added += 1
                picked_any = True
                if not all_photos:
                    break
            if picked_any:
                seen_uris.add(uri)
            if added >= cap:
                break

    # 1) Assamese macaque: maximize open-licensed wild records (iNat + GBIF + Wikimedia)
    add_inat(
        "https://api.inaturalist.org/v1/observations?taxon_name=Macaca%20assamensis"
        "&photos=true&quality_grade=research&photo_license=cc0,cc-by,cc-by-sa&per_page=200",
        "Macaca assamensis",
        "Range-wide",
        "assamese_wild",
        cap=200,
        all_photos=True,
    )
    # GBIF worldwide Macaca assamensis
    for offset in (0, 300):
        g = http_json(
            f"https://api.gbif.org/v1/occurrence/search?scientificName=Macaca%20assamensis&mediaType=StillImage&limit=300&offset={offset}",
            timeout=35,
        )
        for row in g.get("results", []):
            ref = (row.get("references") or row.get("occurrenceID") or "").rstrip("/")
            occ_url = f"https://www.gbif.org/occurrence/{row['key']}"
            if ref in seen_uris or occ_url in seen_uris:
                continue
            for m in row.get("media", []):
                lic = m.get("license") or ""
                if "by-nc" in lic.lower() or not any(x in lic for x in ("/by/4.0", "/zero/1.0", "/by-sa/4.0")):
                    continue
                img_url = (m.get("identifier") or "").replace("/original.", "/large.")
                if not img_url.startswith("https://"):
                    continue
                pid = img_url.split("/")[-2] if "inaturalist" in img_url else hashlib.sha256(img_url.encode()).hexdigest()[:10]
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                seen_uris.add(occ_url)
                creator = m.get("creator") or occ_url
                cands.append({
                    "id": f"gbif_{pid}",
                    "source": "observation",
                    "species": "Macaca assamensis",
                    "context": "assamese_gbif",
                    "region": "Nepal" if row.get("countryCode") == "NP" else "Range-wide",
                    "url": img_url,
                    "reference": occ_url,
                    "license": lic,
                    "credit": creator,
                    "group": ref or occ_url,
                    "contributor": hashlib.sha256(creator.casefold().encode()).hexdigest()[:20],
                    "observed": (row.get("eventDate") or "")[:10] or None,
                })
                break

    for cat in ("Category:Macaca_assamensis", "Category:Quality_images_of_Macaca_assamensis", "Category:Macaca_assamensis_in_Thailand"):
        cands.extend(commons_category_files(cat, "Macaca assamensis", seen_urls, limit=100))

    # 2) Langurs (prioritize Himalayan/Nepal Semnopithecus schistaceus & S. hector, plus S. entellus in rural/urban contexts)
    add_inat(
        "https://api.inaturalist.org/v1/observations?taxon_name=Semnopithecus%20schistaceus"
        "&photos=true&quality_grade=research&photo_license=cc0,cc-by,cc-by-sa&per_page=150",
        "Semnopithecus schistaceus",
        "Range-wide",
        "langur_himalayan",
        cap=45,
        all_photos=False,
    )
    add_inat(
        "https://api.inaturalist.org/v1/observations?taxon_name=Semnopithecus%20hector"
        "&photos=true&quality_grade=research&photo_license=cc0,cc-by,cc-by-sa&per_page=150",
        "Semnopithecus hector",
        "Range-wide",
        "langur_tarai",
        cap=25,
        all_photos=False,
    )
    for q in ("farm", "roof", "street", "garden", "field"):
        add_inat(
            f"https://api.inaturalist.org/v1/observations?taxon_name=Semnopithecus%20entellus&q={q}"
            "&photos=true&quality_grade=research&photo_license=cc0,cc-by&per_page=50",
            "Semnopithecus entellus",
            "Range-wide",
            f"langur_{q}",
            cap=10,
            all_photos=False,
        )
    for cat, sp in [
        ("Category:Semnopithecus_schistaceus", "Semnopithecus schistaceus"),
        ("Category:Semnopithecus_hector", "Semnopithecus hector"),
    ]:
        cands.extend(commons_category_files(cat, sp, seen_urls, limit=60))

    # 3) Wild/urban/Nepal/farm Rhesus macaques (Macaca mulatta)
    cands.extend(commons_category_files("Category:Macaca_mulatta_in_Nepal", "Macaca mulatta", seen_urls, limit=100))
    # iNat Macaca mulatta in Nepal/North India bounding box (77E-89E, 26N-32N)
    add_inat(
        "https://api.inaturalist.org/v1/observations?taxon_name=Macaca%20mulatta"
        "&nelat=32.0&nelng=89.0&swlat=26.0&swlng=77.0"
        "&photos=true&quality_grade=research&photo_license=cc0,cc-by&per_page=150",
        "Macaca mulatta",
        "Range-wide",
        "rhesus_himalaya",
        cap=60,
        all_photos=False,
    )
    for q in ("farm", "roof", "street", "garden", "field"):
        add_inat(
            f"https://api.inaturalist.org/v1/observations?taxon_name=Macaca%20mulatta&q={q}"
            "&photos=true&quality_grade=research&photo_license=cc0,cc-by&per_page=50",
            "Macaca mulatta",
            "Range-wide",
            f"rhesus_{q}",
            cap=12,
            all_photos=False,
        )

    def dl(rec):
        dest = root / "images" / (rec["id"] + ".jpg")
        if dest.exists():
            with Image.open(dest) as im:
                rec["width"], rec["height"] = im.size
            rec["file"] = dest.relative_to(root).as_posix()
            return rec
        try:
            raw = http_get(rec["url"], timeout=35)
            sz = save_clean_rgb(raw, dest)
            if sz:
                rec["width"], rec["height"] = sz
                rec["file"] = dest.relative_to(root).as_posix()
                return rec
        except Exception as exc:
            print("FieldObs skip:", rec["id"], str(exc)[:60], flush=True)
        return None

    print(f"Downloading {len(cands)} open-licensed iNat/GBIF/Wikimedia field photos...", flush=True)
    with ThreadPoolExecutor(5) as pool:
        kept = [r for r in pool.map(dl, cands) if r is not None]
    (root / "field_obs_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    from collections import Counter
    print("FieldObs ready by species:", dict(Counter(r["species"] for r in kept)), flush=True)
    return dict(Counter(r["species"] for r in kept))


def fetch_wcs_more(wcs_ids: set[str], wcs_holdout_locs: set[str]) -> dict:
    root = OUT / "wcs_more"
    (root / "images").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA / "raw/indexes/wcs.zip") as z:
        d = json.load(z.open(z.filelist[0]))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    ann = defaultdict(list)
    for a in d["annotations"]:
        ann[a["image_id"]].append(a)

    BASE_URL = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/"
    target_rows = []
    distractor_pool = []
    target_species = {"macaca assamensis", "macaca mulatta"}
    asian_countries = {"lao", "idn", "tha", "khm", "mys", "ind", "npl", "mmr", "vnm"}
    distractor_genera = {"bos", "bubalus", "canis", "gallus", "sus", "muntiacus", "felis"}

    for im in d["images"]:
        if im["id"] in wcs_ids or im.get("corrupt") or not im["file_name"].startswith("animals/"):
            continue
        loc = "wcs:" + str(im["location"])
        if loc in wcs_holdout_locs:
            continue
        boxes = ann[im["id"]]
        if not boxes or not all(a.get("bbox") and not a["sequence_level_annotation"] for a in boxes):
            continue
        names = {cats[a["category_id"]] for a in boxes}
        if names <= target_species:
            target_rows.append((im, boxes, names, "local_species_abroad"))
        elif im.get("country_code") in asian_countries and isinstance(im.get("datetime"), str):
            hour = int(im["datetime"][11:13])
            if hour in range(6, 18) and all(n.split()[0] in distractor_genera for n in names):
                distractor_pool.append((im, boxes, names, "day_distractor"))

    random.Random(713).shuffle(distractor_pool)
    used_seq = set()
    used_loc = set()
    picked = list(target_rows)
    dist_n = 0
    for item in distractor_pool:
        if dist_n >= 80:
            break
        im = item[0]
        if im["seq_id"] in used_seq or im["location"] in used_loc:
            continue
        used_seq.add(im["seq_id"])
        used_loc.add(im["location"])
        picked.append(item)
        dist_n += 1

    def dl(item):
        im_row, boxes, names, ctx = item
        dest = root / "images" / (im_row["id"] + ".jpg")
        w, h = im_row["width"], im_row["height"]
        yolo_boxes = [] if ctx == "day_distractor" else [
            [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
            for x, y, bw, bh in (b["bbox"] for b in boxes)
        ]
        if any(not (bw > 0 and bh > 0 and 0 <= cx <= 1 and 0 <= cy <= 1) for cx, cy, bw, bh in yolo_boxes):
            return None
        if not dest.exists():
            try:
                raw = http_get(BASE_URL + im_row["file_name"], timeout=45)
                with Image.open(io.BytesIO(raw)) as pil:
                    pil.load()
                    if pil.size != (w, h):
                        return None
                dest.write_bytes(raw)
            except Exception as exc:
                print("WCS skip:", im_row["id"], str(exc)[:60], flush=True)
                return None
        return {
            "id": im_row["id"],
            "file": dest.relative_to(root).as_posix(),
            "country": im_row["country_code"],
            "location": im_row["location"],
            "sequence": im_row["seq_id"],
            "timestamp": str(im_row.get("datetime") or ""),
            "species": "+".join(sorted(n.capitalize() for n in names)),
            "context": ctx,
            "boxes": yolo_boxes,
            "reference": BASE_URL + im_row["file_name"],
        }

    print(f"Downloading {len(picked)} WCS supplement frames ({len(target_rows)} target macaques, {dist_n} day distractors)...", flush=True)
    with ThreadPoolExecutor(5) as pool:
        kept = [r for r in pool.map(dl, picked) if r is not None]
    (root / "wcs_more_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    print(f"WCS more ready: {len(kept)} frames", flush=True)
    return {"wcs_more": len(kept)}


def fetch_agrifield_more() -> dict:
    root = OUT / "agrifield_more"
    (root / "images").mkdir(parents=True, exist_ok=True)
    offsets = (1200, 2800, 4500, 6200, 9500, 11500, 13500, 18500, 21000, 26500)
    rows_to_get = []
    for off in offsets:
        u = (
            "https://datasets-server.huggingface.co/rows?dataset=dtu-pcas%2FAgriField-40K"
            f"&config=default&split=train&length=100&offset={off}"
        )
        data = http_json(u, timeout=45)
        for idx, row in enumerate(data.get("rows", [])):
            if idx % 6 != 0:
                continue
            ridx = int(row["row_idx"])
            src = row["row"]["image"]["src"]
            if not src.startswith("https://datasets-server.huggingface.co/cached-assets/dtu-pcas/AgriField-40K/"):
                continue
            rows_to_get.append((ridx, src))

    def dl(item):
        ridx, src = item
        dest = root / "images" / f"{ridx:05}.jpg"
        if not dest.exists():
            try:
                raw = http_get(src, timeout=35)
                sz = save_clean_rgb(raw, dest)
                if not sz:
                    return None
            except Exception:
                return None
        with Image.open(dest) as im:
            gray = im.convert("L").resize((96, 96), RESIZE)
            st = ImageStat.Stat(gray)
            if st.mean[0] < 45 or st.stddev[0] < 12:
                dest.unlink(missing_ok=True)
                return None
            w, h = im.size
        return {"id": f"af_{ridx:05}", "file": dest.relative_to(root).as_posix(), "width": w, "height": h}

    print(f"Downloading up to {len(rows_to_get)} AgriField-40K crop backgrounds...", flush=True)
    with ThreadPoolExecutor(5) as pool:
        kept = [r for r in pool.map(dl, rows_to_get) if r is not None]
    (root / "agrifield_meta.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    print(f"AgriField more ready: {len(kept)} images", flush=True)
    return {"agrifield_more": len(kept)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="*",
        default=None,
        choices=["openimages", "kyoto_oid", "field_obs", "wcs_more", "agrifield_more"],
    )
    args = parser.parse_args()
    selected = args.sources or ["openimages", "kyoto_oid", "field_obs", "wcs_more", "agrifield_more"]
    OUT.mkdir(parents=True, exist_ok=True)
    intruder_ids, kyoto_oid_ids, (wcs_ids, wcs_holdout_locs) = existing_r2_keys()

    summary = {}
    if "openimages" in selected:
        summary["openimages"] = fetch_openimages(intruder_ids, kyoto_oid_ids)
    oid_used_ids = set()
    oid_meta_path = OUT / "openimages/oid_meta.json"
    if oid_meta_path.exists():
        oid_used_ids = {r["image_id"] for r in json.loads(oid_meta_path.read_bytes())}
    if "kyoto_oid" in selected:
        summary["kyoto_oid"] = fetch_kyoto_oid(intruder_ids, oid_used_ids)
    if "field_obs" in selected:
        summary["field_obs"] = fetch_field_obs()
    if "wcs_more" in selected:
        summary["wcs_more"] = fetch_wcs_more(wcs_ids, wcs_holdout_locs)
    if "agrifield_more" in selected:
        summary["agrifield_more"] = fetch_agrifield_more()
    print("EXPANSION FETCH COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
