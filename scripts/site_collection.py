"""Target camera trapping, wider Kaski coverage and reports of farm foraging."""
import json
import re
from urllib.parse import urlencode

from field_collection import ALLOW, ROOT, SPECIES, already, api, download, read


def sites():
    ids, groups, refs = already()
    for name in ("inat","regional","night"):
        for key,row in read(ROOT/(name+".json")).items():
            ids.add(key)
            groups.add(row["group"])
    data = {}
    queries = [
        ("Nepal","camera_series",dict(user_login="djergy",place_id=7335,taxon_id=43367)),
        ("Kaski search area","local_search",dict(swlat=28.0,swlng=83.65,nelat=28.55,nelng=84.28,taxon_id=43367)),
    ]
    for term in ("crop", "farm", "maize", "orchard", "corn", "field", "agriculture", "paddy"):
        queries.append(("Regional","farm_search",dict(taxon_id=43367,swlat=6,swlng=67,nelat=37,nelng=105,q=term)))
    for region,context,args in queries:
        for page in range(1,5):
            params = dict(**args,photos="true",per_page=100,page=page,
                fields="id,uri,observed_on,quality_grade,description,tags,captive,user.login,taxon.name,photos.id,photos.url,photos.attribution,photos.license_code")
            batch = api("https://api.inaturalist.org/v2/observations?"+urlencode(params))
            for r in batch["results"]:
                group = "inat:"+str(r["id"])
                sp = (r.get("taxon") or {}).get("name")
                ref = r["uri"]
                if r.get("captive") or group in groups or ref in refs or sp not in SPECIES+["Semnopithecus entellus","Semnopithecus","Macaca"]:
                    continue
                if context=="farm_search" and not re.search(r"farm|agricultur|crop|plantation|orchard|maize|paddy|corn|field",str(r.get("description"))+str(r.get("tags")),re.I):
                    continue
                for ph in r["photos"][:5]:
                    key = str(ph["id"])
                    src=ph["url"].replace("/square.","/large.")
                    if not key.isdigit() or key in ids or ph.get("license_code") not in ALLOW or not src.startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/","https://static.inaturalist.org/photos/")):
                        continue
                    tag=sp if r.get("quality_grade")=="research" and " " in sp else "unspecified"
                    data[key]=dict(key=key,group=group,account=r["user"]["login"],region=region,
                        source="observation",reference=ref,context=context,species=tag,
                        credit=ph.get("attribution") or r["user"]["login"],observed=r.get("observed_on"),
                        license=ph["license_code"],url=src)
                    ids.add(key)
            if page*100>=batch["total_results"]:
                break
        print(context,len(data),flush=True)
        (ROOT/"sites.json").write_text(json.dumps(data,indent=2))
    return data


if __name__=="__main__":
    download(sites())
