"""Gather openly licensed Himalayan photos and preserve three local records for inspection only."""
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from PIL import Image
from field_collection import ROOT, OPEN, FARM, CITY, NIGHT, already, api, read, download, fetch


def local_records():
    review = Path("data/review/pokhara")
    review.mkdir(exist_ok=True,parents=True)
    result = []
    for p in [Path("data/raw/indexes/Macaca.json"),*Path("data/raw/conservation").glob("Nepal-*.json"),
              Path("data/raw/indexes/Semnopithecus.json")]:
        for r in read(p)["results"]:
            if r["key"] not in (5018031788,4883255024,5024125245):
                continue
            for i,photo in enumerate(r["media"]):
                src = photo["identifier"]
                if not src.startswith(("https://live.staticflickr.com/","https://observation.org/photos/")):
                    continue
                dest = review/f'{r["key"]}_{i}.jpg'
                entry = dict(species=r["species"],area=r.get("locality"),credit=photo.get("creator",r.get("recordedBy")),
                             reference=f'https://www.gbif.org/occurrence/{r["key"]}',source=src,license=photo["license"],
                             restriction="Original for inspection only. Excluded from all dataset splits and redistribution.")
                result.append(entry)
                try:
                    payload = dest.read_bytes() if dest.exists() else fetch(src,1)
                    with Image.open(io.BytesIO(payload)) as im:
                        im.load()
                        if im.format!="JPEG":
                            raise ValueError("Not JPEG")
                    if not dest.exists():
                        dest.write_bytes(payload)
                    entry.update(file=dest.name,sha256=hashlib.sha256(payload).hexdigest())
                except (OSError,ValueError) as e:
                    print("Local record unavailable",r["key"],str(e)[:70])
    (review/"credits.json").write_text(json.dumps(result,indent=2))
    print("Local inspection records",sum("file" in x for x in result),len(result),flush=True)


def regional():
    ids, groups, refs = already()
    ids.update(read(ROOT/"inat.json"))
    data = {}
    for species,limit in [("Macaca assamensis",100),("Semnopithecus schistaceus",90),("Macaca mulatta",170)]:
        choices = []
        for page in range(1,9):
            args = dict(swlat=26,swlng=73,nelat=34,nelng=97,taxon_name=species,
                        quality_grade="research",photos="true",captive="false",per_page=100,page=page,
                        photo_license="cc-by,cc0,cc-by-sa",order_by="votes",order="desc",
                        fields="id,uri,description,tags,observed_on,captive,user.login,taxon.name,photos.id,photos.url,photos.attribution,photos.license_code")
            try:
                batch = api("https://api.inaturalist.org/v2/observations?"+urlencode(args))
            except (OSError,ValueError) as e:
                print(str(e)[:100],flush=True)
                break
            for r in batch["results"]:
                ref = r["uri"].rstrip("/")
                group = "inat:"+str(r["id"])
                if r.get("captive") or r["taxon"]["name"]!=species or group in groups or ref in refs:
                    continue
                notes = (r.get("description") or "")+" "+" ".join(r.get("tags") or [])
                ctx = "farm_candidate" if FARM.search(notes) else "lowlight_candidate" if NIGHT.search(notes) else "settlement_candidate" if CITY.search(notes) else "regional_observation"
                for ph in r["photos"]:
                    key = str(ph["id"])
                    lic = ph.get("license_code")
                    if not key.isdigit() or key in ids or lic not in OPEN:
                        continue
                    url = ph["url"].replace("/square.","/large.")
                    if not url.startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/","https://static.inaturalist.org/photos/")):
                        continue
                    choices.append(dict(key=key,group=group,species=species,context=ctx,
                        source="observation",region="Regional",account=r["user"]["login"],
                        observed=r["observed_on"],reference=ref,credit=ph.get("attribution") or r["user"]["login"],
                        license=lic,url=url))
                    ids.add(key)
                    break
            if page*100>=batch["total_results"]:
                break
        days = set()
        for r in sorted(choices,key=lambda x:(x["context"]=="regional_observation",x["context"],hashlib.sha256(x["key"].encode()).hexdigest())):
            day = (r["account"],r["observed"])
            if day in days:
                continue
            days.add(day)
            data[r["key"]]=r
            if len(days)>=limit:
                break
        (ROOT/"regional.json").write_text(json.dumps(data,indent=2))
        print(species,len(choices),len(days),flush=True)
    return data


if __name__=="__main__":
    local_records()
    download(regional())
