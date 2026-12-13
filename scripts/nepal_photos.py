"""Prepare Nepal observation photos for review only, never as unlabelled negatives."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
from io import BytesIO

SOURCES = Path("data/raw/indexes")
OUTPUT = Path("data/review/nepal")
AREA = ("https://api.inaturalist.org/v1/observations?taxon_id=43367&photos=true"
        "&nelat=28.36&nelng=84.15&swlat=28.05&swlng=83.82&per_page=100")
COUNTRY = "https://api.gbif.org/v1/occurrence/search?scientificName={}&country=NP&mediaType=StillImage&limit=300"
TAXA = {"Macaca mulatta", "Macaca assamensis", "Semnopithecus schistaceus"}


def records(key, url):
    src = SOURCES / (key + ".json")
    if not src.exists():
        with urlopen(url, timeout=120) as r:
            src.write_bytes(r.read())
    return json.loads(src.read_bytes())["results"]


def select():
    photos = {}
    for r in records("primates", AREA):
        if r["quality_grade"] != "research" or r["captive"] or r["taxon"]["name"] not in TAXA:
            continue
        for photo in r["photos"]:
            if photo["license_code"] not in {"cc0", "cc-by", "cc-by-nc"}:
                continue
            photos[str(photo["id"])] = dict(region="Pokhara vicinity", species=r["taxon"]["name"],
                source=r["uri"], license=photo["license_code"], credit=photo["attribution"],
                url=photo["url"].replace("/square.", "/large."))
    for genus in ("Macaca", "Semnopithecus"):
        for r in records(genus, COUNTRY.format(genus)):
            if r.get("species") not in TAXA or r.get("countryCode") != "NP":
                continue
            for m in r["media"]:
                lic = m.get("license","")
                if not lic.endswith(("/by/4.0/", "/zero/1.0/")):
                    continue
                url = m["identifier"].replace("/original.", "/large.")
                if not url.startswith("https://inaturalist-open-data.s3.amazonaws.com/photos/"):
                    continue
                key = url.split("/")[-2]
                photos.setdefault(key, dict(region="Nepal", species=r["species"],
                    source="https://www.gbif.org/occurrence/"+str(r["key"]),
                    license=lic, credit=m.get("creator"), url=url))
                break
    return photos


def fetch(pair):
    key, row = pair
    if not key.isdigit() or not row["url"].startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/",
                                                     "https://static.inaturalist.org/photos/")):
        raise ValueError(key)
    dest = OUTPUT / ("noncommercial" if row["license"] == "cc-by-nc" else "open") / (key+".jpg")
    dest.parent.mkdir(exist_ok=True, parents=True)
    try:
        if not dest.exists():
            with urlopen(row["url"], timeout=45) as r:
                raw = r.read()
            im = Image.open(BytesIO(raw)).convert("RGB")
            im.save(dest, quality=95)
        with Image.open(dest) as im:
            im.load()
            row.update(width=im.width, height=im.height, file=dest.relative_to(OUTPUT).as_posix())
    except OSError as err:
        print(key, str(err)[:70], flush=True)


if __name__ == "__main__":
    SOURCES.mkdir(parents=True, exist_ok=True)
    photos = select()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, photos.items()))
    (OUTPUT / "credits.json").write_text(json.dumps(photos, indent=2), encoding="utf8")
    print(sum("file" in r for r in photos.values()), "of", len(photos))
