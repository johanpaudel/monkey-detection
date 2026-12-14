"""Retrieve photo-specific Creative Commons records. Strip coordinates and EXIF on export."""
import hashlib
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

ROOT = Path("data/raw/field_collection")
IMAGES = ROOT/"images"
INAT = "https://api.inaturalist.org/v1/"
SPECIES = ["Macaca mulatta", "Macaca assamensis", "Semnopithecus schistaceus", "Semnopithecus hector"]
FARM = re.compile(r"\b(farms?|agricultur\w*|crops?|maize|corn\w*|paddy|plantations?|orchards?|rice fields?|farmland|wheat|millet|sugarcane|fields?|धान|खेत|बारी)\b",re.I)
CITY = re.compile(r"\b(roof\w*|rooftop\w*|houses?|balcon\w*|wires?|streets?|buildings?|town|villages?|urban|city|houses?|market|railway|gardens?|roads?)\b",re.I)
NIGHT = re.compile(r"\b(camera trap\w*|trail cam\w*|night\w*|infrared|nocturnal|cctv|dusk|dawn)\b",re.I)
ALLOW = {"cc0","cc-by","cc-by-sa","cc-by-nc","cc-by-nc-sa"}
OPEN = {"cc0","cc-by","cc-by-sa"}


def read(p):
    return json.loads(p.read_bytes())


def fetch(url, attempts=3):
    for turn in range(attempts):
        try:
            with urlopen(Request(url, headers={"User-Agent":"PokharaMonkeyResearch/1.0 (educational image dataset)"}),timeout=28) as f:
                return f.read()
        except OSError as e:
            if turn == attempts-1 or getattr(e,"code",0) in (403,404):
                raise
            time.sleep(10 if getattr(e,"code",0)==429 else 2)


def api(url):
    p = ROOT/"queries"/(hashlib.sha256(url.encode()).hexdigest()+".json")
    if not p.exists():
        time.sleep(1.1)
        result = json.loads(fetch(url))
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(result),encoding="utf8")
    return read(p)


def already():
    if (ROOT/"reviewed.json").exists():
        raise FileExistsError("This photo collection has saved reviews. Use a fresh working copy to run new searches.")
    ids, groups, urls = set(), set(), set()
    for p in ("data/review/nepal/credits.json","data/review/farms/credits.json",
              "data/raw/conservation/nepal/credits.json","data/raw/expansion/field_obs/field_obs_meta.json"):
        for r in (lambda v: v.values() if isinstance(v,dict) else v)(read(Path(p))):
            url = r.get("url","")
            k = re.search('/photos/([0-9]+)/',url)
            ids.add(k[1] if k else Path(r.get("file","")).stem)
            urls.add(r.get("reference",r.get("source","")).rstrip("/"))
    base = Path("data/raw/release-3/manifest.jsonl")
    if not base.exists():
        base = Path("data/unified/manifest.jsonl")
    for r in map(json.loads,base.read_bytes().splitlines()):
        groups.add(r["group"])
    return ids,groups,urls


def collect():
    ids, groups, urls = already()
    place = next(p["id"] for p in api(INAT+"places/autocomplete?q=Nepal")["results"] if p["name"]=="Nepal")
    searches = [("Pokhara vicinity",dict(swlat=28.05,swlng=83.82,nelat=28.36,nelng=84.15,taxon_id=43367),3)]
    for species in SPECIES:
        searches.append(("Nepal",dict(place_id=place,taxon_name=species),15))
    for q in ("crop","maize","farm","rice field","orchard","corn","agriculture","field","camera trap","night","rooftop","electric wire","village","roadside"):
        for sp in ("Macaca mulatta","Macaca assamensis","Semnopithecus"):
            searches.append(("Regional",dict(taxon_name=sp,q=q,swlat=6,swlng=67,nelat=37,nelng=105),1))
    data = {}
    for area, args, pages in searches:
        for page in range(1,pages+1):
            url = "https://api.inaturalist.org/v2/observations?"+urlencode(dict(**args,photos="true",quality_grade="research",captive="false",per_page=100,page=page,order_by="id",order="asc",
                    fields="id,uri,description,tags,observed_on,captive,user.login,taxon.name,photos.id,photos.url,photos.attribution,photos.license_code"))
            try:
                batch = api(url)
            except (OSError,ValueError) as e:
                print("Skipped query",args,page,str(e)[:75],flush=True)
                break
            for r in batch["results"]:
                sp = r["taxon"]["name"]
                if r.get("captive") or sp not in SPECIES:
                    continue
                ref = r["uri"].rstrip("/")
                group = "inat:"+str(r["id"])
                if group in groups or ref in urls:
                    continue
                notes = (r.get("description") or "")+" "+" ".join(r.get("tags") or [])
                tag = "farm_candidate" if FARM.search(notes) else "lowlight_candidate" if NIGHT.search(notes) else "settlement_candidate" if CITY.search(notes) else "wild_observation"
                if area=="Regional" and tag=="wild_observation":
                    continue
                used = 0
                for ph in sorted(r["photos"],key=lambda p:p.get("license_code") not in OPEN):
                    key = str(ph["id"])
                    lic = ph.get("license_code")
                    if not key.isdigit() or key in ids or lic not in ALLOW:
                        continue
                    if lic not in OPEN and area!="Pokhara vicinity" and tag not in ("farm_candidate","lowlight_candidate"):
                        if area=="Regional" or used or (sp=="Macaca mulatta" and tag!="settlement_candidate"):
                            continue
                    src = ph["url"].replace("/square.","/large.")
                    if not src.startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/","https://static.inaturalist.org/photos/")):
                        continue
                    data[key]=dict(key=key,source="observation",reference=ref,group=group,
                        credit=ph.get("attribution") or r["user"]["login"],account=r["user"]["login"],
                        observed=r["observed_on"],species=sp,license=lic,url=src,context=tag,region=area)
                    ids.add(key)
                    used+=1
                    if used>=(5 if area=="Pokhara vicinity" else 2 if tag!="wild_observation" or lic in OPEN else 1):
                        break
            (ROOT/"inat.json").write_text(json.dumps(data,indent=2))
            print(area,args.get("taxon_name"),args.get("q"),page,batch["total_results"],"cumulative",len(data),flush=True)
            if page*100>=batch["total_results"]:
                break
    return data


def save(r, strict=False):
    dest = IMAGES/(r["key"]+".jpg")
    try:
        if not dest.exists():
            with Image.open(io.BytesIO(fetch(r["url"],1 if strict else 2))) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
                if min(img.size)<180:
                    return False
                img.thumbnail((1600,1600))
                img.save(dest,quality=95)
        with Image.open(dest) as im:
            im.load()
        return True
    except (ValueError,OSError) as e:
        if strict and getattr(e,"code",0) in (403,429,503):
            raise
        print(r["key"],str(e)[:90],flush=True)
        return False


def download(data):
    IMAGES.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        print("Decoded",sum(pool.map(save,data.values())),"of",len(data),flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==2 and sys.argv[1] in ("inat","regional","sites","night"):
        download(read(ROOT/(sys.argv[1]+".json")))
    elif len(sys.argv)>1:
        raise SystemExit("Choose inat, regional, sites or night")
    else:
        download(collect())
