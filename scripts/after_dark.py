"""Screen timestamped observations for real dark scenes and search farm place descriptions."""
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import urlencode
from PIL import Image,ImageStat
from field_collection import ROOT, read, fetch, already, api, ALLOW, OPEN, FARM, SPECIES, download


def preview(r):
    if r["context"]!="night_candidate":
        return True
    dest = ROOT/"light_check"/(r["key"]+".jpg")
    try:
        if not dest.exists():
            raw = fetch(r["url"].replace("/large.","/small."),1)
            with Image.open(BytesIO(raw)) as img:
                img.convert("RGB").resize((96,72)).save(dest,quality=85)
        with Image.open(dest) as img:
            light = img.convert("L")
            r["mean_light"] = round(ImageStat.Stat(light).mean[0],1)
            return r["mean_light"]<64 or sum(light.histogram()[:42])>0.5*96*72
    except (ValueError,OSError):
        return False


def night():
    ids, groups, refs = already()
    for file in ["inat","regional"]:
        for k,r in read(ROOT/(file+".json")).items():
            ids.add(k)
            groups.add(r["group"])
    records = {}
    for sp in SPECIES:
        for page in range(1,12):
            args = dict(swlat=6,swlng=67,nelat=37,nelng=105,taxon_name=sp,
                        quality_grade="research",photos="true",captive="false",per_page=100,page=page,
                        hour="19,20,21,22,23,0,1,2,3,4",fields="id,uri,observed_on,time_observed_at,captive,user.login,taxon.name,photos.id,photos.url,photos.attribution,photos.license_code,place_ids")
            batch = api("https://api.inaturalist.org/v2/observations?"+urlencode(args))
            for r in batch["results"]:
                group = "inat:"+str(r["id"])
                if group in groups or r["uri"] in refs or r["taxon"]["name"] != sp or r.get("captive"):
                    continue
                for ph in sorted(r["photos"],key=lambda p:p.get("license_code") not in OPEN):
                    key = str(ph["id"])
                    url = ph["url"].replace("/square.","/large.")
                    if key in ids or ph.get("license_code") not in ALLOW or not url.startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/","https://static.inaturalist.org/photos/")):
                        continue
                    records[key]=dict(key=key,source="observation",reference=r["uri"],group=group,credit=ph.get("attribution") or r["user"]["login"],
                        account=r["user"]["login"],observed=r.get("time_observed_at"),species=sp,
                        license=ph["license_code"],url=url,context="night_candidate",
                        region="Nepal" if 7335 in (r.get("place_ids") or []) else "Regional")
                    break
            if page*100>=batch["total_results"]:
                break
        print(sp,len(records),flush=True)
    (ROOT/"light_check").mkdir(exist_ok=True)
    output = {}
    with ThreadPoolExecutor(4) as pool:
        for r,good in zip(records.values(),pool.map(preview,records.values())):
            if good:
                output[r["key"]]=r
    (ROOT/"night.json").write_text(json.dumps(output,indent=2))
    print("Low-light candidates",len(output),flush=True)
    download(output)


if __name__=="__main__":
    night()
