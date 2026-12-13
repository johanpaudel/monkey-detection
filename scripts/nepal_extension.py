"""Retrieve additional species-linked GBIF photos, leaving NC observations for review only."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from conservation import STORE, get
import nepal_photos as np_photos


def acquire():
    np_photos.OUTPUT = STORE/"nepal"
    np_photos.OUTPUT.mkdir(exist_ok=True,parents=True)
    previous = set(json.loads(Path("data/review/nepal/credits.json").read_bytes()))
    additional = {}
    for genus, offset in [("Macaca",0),("Macaca",300),("Macaca",600),("Semnopithecus",300)]:
        page = np_photos.SOURCES/"Macaca.json" if not offset else STORE/(
            "Nepal-langur.json" if genus=="Semnopithecus" else f"Nepal-{offset}.json")
        if not page.exists():
            with urlopen(np_photos.COUNTRY.format(genus)+f"&offset={offset}",timeout=100) as response:
                page.write_bytes(response.read())
        for r in json.loads(page.read_bytes())["results"]:
            if r.get("species") not in np_photos.TAXA or r.get("countryCode")!="NP":
                continue
            for photo in r["media"]:
                lic = photo.get("license","")
                if lic.endswith("/by-nc/4.0/") and r["species"]=="Macaca assamensis":
                    lic = "cc-by-nc"
                elif not lic.endswith(("/by/4.0/","/zero/1.0/")):
                    continue
                url = photo["identifier"].replace("/original.", "/large.")
                if not url.startswith("https://inaturalist-open-data.s3.amazonaws.com/photos/"):
                    continue
                key = url.split("/")[-2]
                if key in previous:
                    break
                additional.setdefault(key,dict(region="Nepal",species=r["species"],
                    source="https://www.gbif.org/occurrence/"+str(r["key"]), license=lic,
                    credit=photo.get("creator"), url=url, observed=r.get("eventDate","")[:10]))
                break
    for taxon in ("Macaca assamensis", "Semnopithecus schistaceus"):
        page = STORE / ("region-"+taxon.split()[0]+".json")
        if not page.exists():
            url = ("https://api.inaturalist.org/v1/observations?taxon_name="+taxon.replace(" ","%20")+
                   "&photos=true&quality_grade=research&photo_license=cc-by,cc0&per_page=100&order_by=observed_on")
            with urlopen(url,timeout=120) as response:
                page.write_bytes(response.read())
        days = set()
        for r in json.loads(page.read_bytes())["results"]:
            day = (r["user"]["id"], r["observed_on"])
            if day in days or r.get("captive") or r["taxon"]["name"] != taxon:
                continue
            photo = r["photos"][0]
            key = str(photo["id"])
            if key in previous or key in additional or photo["license_code"] not in ("cc-by","cc0"):
                continue
            days.add(day)
            additional[key] = dict(region="Range-wide",species=taxon,
                source=r["uri"],license=photo["license_code"],credit=photo["attribution"],
                url=photo["url"].replace("/square.", "/large."),observed=r["observed_on"])
            if len(days)==40:
                break
    print("Selected",len(additional),flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(np_photos.fetch,additional.items()))
        extra = json.loads((STORE/"extra.json").read_bytes())
        list(pool.map(get,extra))
    (np_photos.OUTPUT/"credits.json").write_text(json.dumps(additional,indent=2))
    print("Retrieved",sum("file" in r for r in additional.values()),flush=True)


if __name__=="__main__":
    acquire()
