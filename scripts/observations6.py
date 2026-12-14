"""Find new research-grade photos with photo-level permission for reuse."""
import io
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from PIL import Image,ImageOps

import unify
from field_review import catalog
from fetch_release6 import previous, ROOT, TMP, get


def search():
    base=previous()
    seen={r["key"] for r in base}|set(catalog())
    groups={r["group"] for r in base}
    held={r["contributor"] for r in base if r["split"]!="train" and r.get("contributor")}
    for row in unify.read(ROOT.parent/"field_obs/field_obs_meta.json"):
        seen.add(row["id"].removeprefix("inat_"))
    out=[]
    for sp,limit in [("Macaca assamensis",135),("Semnopithecus schistaceus",45),
                     ("Semnopithecus hector",35),("Macaca mulatta",330)]:
        counts=Counter()
        start=len(out)
        for page in range(1,13):
            params=dict(taxon_name=sp,per_page=100,page=page,quality_grade="research",captive="false",
                        photos="true",photo_license="cc0,cc-by,cc-by-sa",order_by="id",order="asc",
                        fields="id,uri,observed_on,captive,user.login,taxon.name,photos.id,photos.url,photos.attribution,photos.license_code,place_ids")
            if sp=="Macaca mulatta":
                params.update(swlat=20,swlng=69,nelat=36,nelng=96)
            cache=TMP/f"observation-{sp.replace(' ','-')}-{page}.json"
            if not cache.exists():
                time.sleep(1.3)
                cache.write_bytes(get("https://api.inaturalist.org/v2/observations?"+urlencode(params)))
            batch=unify.read(cache)
            for rec in batch["results"]:
                group="inat:"+str(rec["id"])
                if rec.get("captive") or rec["taxon"]["name"]!=sp or group in groups:
                    continue
                user=rec["user"]["login"]
                if unify.contributor_hash(user,user) in held:
                    continue
                chosen=0
                for ph in rec["photos"]:
                    k=str(ph["id"])
                    lic=ph.get("license_code")
                    url=ph["url"].replace("/square.","/large.")
                    if k in seen or not k.isdigit() or lic not in {"cc-by","cc-by-sa","cc0"}:
                        continue
                    if not re.match(r"^https://(inaturalist-open-data\.s3\.amazonaws\.com|static\.inaturalist\.org)/photos/\d+/",url):
                        continue
                    credit=ph.get("attribution") or user
                    c=unify.contributor_hash(credit,user)
                    if c in held or counts[user]>=12:
                        continue
                    out.append(dict(uid="obs6_"+k,key=k,source="observation",group=group,contributor=c,
                                    species=sp,region="Nepal" if 7335 in (rec.get("place_ids") or []) else "Regional",
                                    credit=credit,license=lic,reference=rec["uri"],observed=rec.get("observed_on"),
                                    context="wild_observation",url=url,annotation="draft",method="YOLOWorld proposal"))
                    counts[user]+=1
                    seen.add(k)
                    chosen+=1
                    if chosen>=(3 if sp=="Macaca assamensis" else 1):
                        break
                if len(out)-start>=limit:
                    break
            print(sp,page,batch['total_results'],len(out)-start,flush=True)
            if len(out)-start>=limit or page*100>=batch["total_results"]:
                break
    (ROOT/"observation-pool.json").write_text(json.dumps(out))
    return out


def save(r):
    dest=ROOT/"images"/(r["uid"]+".jpg")
    if dest.exists():
        return True
    try:
        with Image.open(io.BytesIO(get(r["url"]))) as img:
            if min(img.size)<260:
                return False
            img=ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((1280,1280))
            img.save(dest,quality=94)
        return True
    except OSError as exc:
        if getattr(exc,"code",None) in (429,503):
            raise
        return False


def propose():
    import torch
    from ultralytics import YOLOWorld
    torch.set_num_threads(4)
    model=YOLOWorld("models/yolov8s-worldv2.pt")
    model.set_classes(["monkey","macaque","langur"])
    pool=unify.read(ROOT/"observation-pool.json")
    out=ROOT/"obs.json"
    data=unify.read(out) if out.exists() else []
    done={r["key"] for r in data}
    for i in range(0,len(pool),6):
        rows=[r for r in pool[i:i+6] if r["key"] not in done and (ROOT/"images"/(r["uid"]+".jpg")).exists()]
        if not rows:
            continue
        paths=[str(ROOT/"images"/(r["uid"]+".jpg")) for r in rows]
        for row,result in zip(rows,model.predict(paths,imgsz=704,conf=.09,iou=.45,agnostic_nms=True,verbose=False)):
            boxes=[]
            for box in result.boxes:
                x,y,w,h=map(float,box.xywhn[0])
                if min(w,h)<.012:
                    continue
                w,h=min(w,1.0),min(h,1.0)
                boxes.append([max(w/2,min(x,1-w/2)),max(h/2,min(y,1-h/2)),w,h])
            row["boxes"]=boxes
            data.append(row)
        out.write_text(json.dumps(data))
        if i%30==0:
            print("proposals",len(data),flush=True)
    print("Total",len(data),sum(bool(r["boxes"]) for r in data))


if __name__=="__main__":
    if "propose" in sys.argv:
        propose()
    else:
        TMP.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(4) as p:
            print("Saved",sum(p.map(save,search())))
