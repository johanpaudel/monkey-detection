"""Collect genuinely new WCS and Open Images training records for local screening."""
import csv
import hashlib
import io
import http.client
import threading
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import zipfile

from PIL import Image

import fetch_sources as fs
import unify

ROOT = fs.DATA / "expansion/r6"
TMP = Path("data/cache/r6")
INDEX = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
OID = "https://s3.amazonaws.com/open-images-dataset/train/"
WCS = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/"
PREVIOUS = fs.DATA / "release-5"
UA = "PokharaDatasetReview/1.0 (image annotation research)"


def previous():
    base = PREVIOUS if PREVIOUS.exists() else unify.ACTIVE
    return list(unify.records(base / "manifest.jsonl"))


def get(url, span=None):
    headers = {"User-Agent": UA}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]-1}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=55) as r:
                if span and (r.status != 206 or not r.headers["Content-Range"].startswith(
                        f"bytes {span[0]}-{span[1]-1}/")):
                    raise ValueError("Unexpected HTTP range")
                data = r.read()
                if span and len(data) != span[1] - span[0]:
                    raise ValueError("Truncated HTTP range")
                return data
        except HTTPError as exc:
            if exc.code in (403, 404, 429, 503) or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def index():
    """Keep the compact attribution table for the labeled image IDs only."""
    ROOT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    if not (ROOT/"train.csv").exists():
        entry = next(i for i in fs.index("intruder") if i.filename.endswith("train.csv"))
        part = get(fs.INTRUDER, (5552139274, 5552505076))
        (ROOT/"train.csv").write_bytes(fs.member(entry, part))
    with (ROOT/"train.csv").open(newline="") as f:
        ids = {row["filename"][:-4] for row in csv.DictReader(f)}
    total, size = 638407721, 8000000

    def piece(n):
        p = TMP/f"oid-index-{n:09d}.part"
        end = min(total, n+size)
        if not p.exists() or p.stat().st_size != end-n:
            p.write_bytes(get(INDEX,(n,end)))
        return p

    with ThreadPoolExecutor(5) as pool:
        files = []
        for i,p in enumerate(pool.map(piece,range(0,total,size))):
            files.append(p)
            if i % 10 == 0:
                print(i+1,"index pieces",flush=True)

    def lines():
        tail = b""
        for p in files:
            chunk = tail + p.read_bytes()
            end = chunk.rfind(b"\n")+1
            tail = chunk[end:]
            yield from io.StringIO(chunk[:end].decode("utf8","replace"))
        if tail:
            yield tail.decode("utf8","replace")

    filtered = {r["ImageID"]:r for r in csv.DictReader(lines()) if r["ImageID"] in ids}
    if len(filtered) < 5000:
        raise ValueError(f"Unexpected match count {len(filtered)}")
    (ROOT/"credits.json").write_text(json.dumps(filtered))
    print("Matched",len(filtered),len(ids),flush=True)


def wcs_pool():
    rows = previous()
    old = {r['key'] for r in rows}
    forbidden = {r[k] for r in rows if r['split'] != 'train' for k in ('group','sequence') if k in r}
    seq = {r['sequence'] for r in rows if r.get('sequence')}
    with zipfile.ZipFile(fs.DATA/'indexes/wcs.zip') as z:
        d = json.loads(z.read(z.namelist()[0]))
    cats = {c['id']:c['name'].lower() for c in d["categories"]}
    ann = defaultdict(list)
    for a in d['annotations']:
        ann[a['image_id']].append(a)
    species = set("muntiacus hystrix sus martes rusa lophura arctonyx paguma prionailurus herpestes viverra gallus paradoxurus cuon dremomys viverricula argusianus".split())
    pool = []
    for im in d["images"]:
        k,loc,s = im["id"],"wcs:"+str(im["location"]),im["seq_id"]
        if im["country_code"] not in ("idn","lao") or k in old or s in seq or loc in forbidden or im["corrupt"]:
            continue
        boxes = ann[k]
        if not im["file_name"].startswith("animals/") or not boxes or any(
                not b.get("bbox") or b.get("sequence_level_annotation") for b in boxes):
            continue
        labels = {cats[b['category_id']] for b in boxes}
        if len(labels)!=1:
            continue
        name = labels.pop()
        pos = name.startswith("macaca ")
        if not pos and name.split(" ")[0] not in species:
            continue
        w,h = im["width"],im["height"]
        rects = [[(x+a/2)/w,(y+b/2)/h,a/w,b/h] for x,y,a,b in (r["bbox"] for r in boxes)]
        try:
            unify.checked(rects)
        except ValueError:
            continue
        if len(unify.dedup_boxes(rects,.8))!=len(rects) or any(min(a*w,b*h)<8 for _,_,a,b in rects):
            continue
        dt = str(im.get("datetime") or "")
        dark = len(dt)>13 and dt[11:13].isdigit() and int(dt[11:13]) not in range(6,18)
        context = ("night_proxy" if dark else "distant_proxy" if min(x*y for _,_,x,y in rects)<.01 else "medium_proxy") if pos else (
            "night_distractor" if dark else "day_distractor")
        pool.append(dict(uid="wcs_"+k, key=k, source="WCS", group=loc, sequence=s, observed=dt,
                         region=im["country_code"], species=name.capitalize(),context=context,
                         reference=WCS+im["file_name"], credit="Wildlife Conservation Society",
                         license="CDLA-Permissive-1.0", annotation="WCS", boxes=rects if pos else [],
                         size=[w,h]))
    chosen,used,counts = [],set(),Counter()
    for r in sorted(pool,key=lambda r:(not r["boxes"],r["context"]!="night_proxy",r['key'])):
        k=(bool(r["boxes"]),r['group'])
        if r['sequence'] in used or counts[k]>=5:
            continue
        counts[k]+=1
        used.add(r['sequence'])
        chosen.append(r)
    pos=[r for r in chosen if r['boxes']]
    neg=[r for r in chosen if not r['boxes']]
    print("WCS available",len(pos),len(neg),flush=True)
    return pos[:620]+neg[:645]


_local = threading.local()


def oid_bytes(key, split="train"):
    """Reuse a connection per worker, respecting server backoff."""
    host = "s3.amazonaws.com"
    for attempt in range(2):
        if not getattr(_local,"connection",None):
            _local.connection = http.client.HTTPSConnection(host,timeout=35)
        conn = _local.connection
        try:
            conn.request("GET","/open-images-dataset/"+split+"/"+key+".jpg",headers={"User-Agent":UA})
            response = conn.getresponse()
            data = response.read()
        except (http.client.HTTPException,OSError):
            conn.close()
            _local.connection = None
            if attempt:
                raise OSError("Could not read image")
            continue
        if response.status!=200:
            raise HTTPError(OID+key+".jpg",response.status,response.reason,response.headers,None)
        return data


def fetch_one(r):
    dest = ROOT / "images" / (r['uid']+".jpg")
    if dest.exists():
        return True
    url = r['reference'] if r['source']=="WCS" else OID+r['key']+".jpg"
    try:
        buf = get(url) if r["source"]=="WCS" else oid_bytes(r["key"],r.get("oid_split","train"))
        with Image.open(io.BytesIO(buf)) as im:
            if im.getexif().get(274,1)!=1 or min(im.size)<160 or im.size!=tuple(r.get('size',im.size)):
                return False
            im = im.convert("RGB")
            im.thumbnail((1280,1280), Image.Resampling.LANCZOS)
            tmp = dest.with_suffix(".part")
            im.save(tmp,"JPEG",quality=94)
            tmp.replace(dest)
        return True
    except HTTPError as e:
        if e.code in (429,503):
            raise
        return False
    except (ValueError,OSError):
        return False


def batches(pool,records):
    for start in range(0,len(records),80):
        yield from pool.map(fetch_one,records[start:start+80])


def collect(name, records, workers=7):
    (ROOT/"images").mkdir(exist_ok=True,parents=True)
    path=ROOT/(name+".json")
    path.write_text(json.dumps(records))
    n=0
    with ThreadPoolExecutor(workers) as pool:
        for i,success in enumerate(batches(pool,records),1):
            n+=int(success)
            if i%100==0:
                print(name,i,n,flush=True)
    print(name,"saved",n,len(records),flush=True)


def oid_pool():
    rows=previous()
    used={Path(r['key']).stem for r in rows}
    held={r["contributor"] for r in rows if r["split"]!="train" and r.get("contributor")}
    for name in ("test","val"):
        path=ROOT.parent/"openimages/csv"/(name+"_rot.csv")
        with path.open(encoding="utf8",errors="replace",newline="") as f:
            for r in csv.DictReader(f):
                if r["ImageID"] in used:
                    held.add(unify.contributor_hash(r["Author"],r["ImageID"]))
    with (ROOT.parent/"kyoto_oid/info_openimagesdataset.csv").open(encoding="utf8",errors="replace") as f:
        macaque={r["ImageID"] for r in csv.DictReader(f)}
    meta=unify.read(ROOT/"credits.json")
    labels=defaultdict(list)
    with (ROOT/"train.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            labels[Path(r["filename"]).stem].append(r)
    positives,backgrounds=[],[]
    for k,items in labels.items():
        if k not in meta or k in used or not re.fullmatch("[0-9a-f]{16}",k):
            continue
        m=meta[k]
        if m["License"].rstrip("/")!="https://creativecommons.org/licenses/by/2.0" or m["Rotation"] not in ("0","0.0"):
            continue
        author=m["Author"].strip()
        contrib=unify.contributor_hash(author,k)
        if not author or contrib in held or not m["OriginalLandingURL"].startswith("https://www.flickr.com/"):
            continue
        target=[i for i in items if i['class']=='monkey']
        if not target and (k in macaque or re.search(r"monkey|gibbon|orangutan|macaque|langur|baboon|primate|gorilla|chimp",m['Title'],re.I)):
            continue
        w,h=int(items[0]["width"]),int(items[0]["height"])
        if min(w,h)<260 or len(target)>6:
            continue
        boxes=[]
        for item in target:
            l,t,r,b=[float(item[i]) for i in ("xmin","ymin","xmax","ymax")]
            if not (0<=l<r<=w and 0<=t<b<=h and min(r-l,b-t)>=10):
                break
            boxes.append([(r+l)/(2*w),(t+b)/(2*h),(r-l)/w,(b-t)/h])
        if len(boxes)!=len(target) or len(unify.dedup_boxes(boxes,.8))!=len(boxes):
            continue
        kind="monkey" if target else items[0]["class"]
        ctx="openimages_macaque" if k in macaque else "openimages_monkey" if target else "distractor_"+kind
        row=dict(uid="oid_"+k, key=k, source="openimages", group="oid:"+k, species="unspecified",context=ctx,
                 credit=author, contributor=contrib,reference=m["OriginalLandingURL"],license="CC BY 2.0",
                 annotation="Intruder Detection",boxes=boxes,size=[w,h])
        (positives if target else backgrounds).append(row)
    focus=r"macaque|langur|india|nepal|monkey temple|macaca|rhesus|kathmandu|semnopithecus|assam|delhi|simla|shimla|pokhara"
    def priority(r):
        title=meta[r["key"]]["Title"]
        return (r['key'] not in macaque,not re.search(focus,title,re.I),len(r["boxes"])>3,
                not any(w*h<.04 for x,y,w,h in r['boxes']),r["key"])
    positives.sort(key=priority)
    bg=[]
    for kind in ("dog","cat","person"):
        group=sorted([r for r in backgrounds if r["context"]=="distractor_"+kind],key=lambda r:r["key"])
        bg.extend(group[:470 if kind!="cat" else 380])
    print("Eligible",len(positives),len(bg),flush=True)
    return positives+sorted(bg,key=lambda r:hashlib.sha256(r["key"].encode()).hexdigest())


def kyoto_pool():
    """Derive tight XYWH labels from the individual MacaquePose polygons."""
    rows=previous()
    used={Path(r['key']).stem for r in rows+unify.read(ROOT/"oid.json")}
    used.update(p.stem for p in (ROOT.parent/"kyoto_oid/images").glob("*.jpg"))
    held={r["contributor"] for r in rows if r["split"]!="train" and r.get("contributor")}
    with (ROOT.parent/"openimages/csv/test_rot.csv").open(encoding="utf8",errors="replace") as f:
        for r in csv.DictReader(f):
            if r["ImageID"] in used:
                held.add(unify.contributor_hash(r["Author"],r["ImageID"]))
    with (ROOT.parent/"kyoto_oid/info_openimagesdataset.csv").open(encoding="utf8",errors="replace") as f:
        meta={r["ImageID"]:r for r in csv.DictReader(f)}
    entries={Path(i.filename).stem:i for i in fs.index("kyoto") if i.filename.endswith('.jpg')}
    choices=[]
    with (fs.DATA/"kyoto/annotations.csv").open(encoding="utf8",newline="") as f:
        rd=csv.reader(f)
        next(rd)
        for name,_,polys in rd:
            key=Path(name).stem
            if key not in meta or key in used or key not in entries:
                continue
            r=meta[key]
            if not r["Author"] or unify.contributor_hash(r["Author"],key) in held or not r["License"].rstrip("/").endswith("/by/2.0"):
                continue
            ind=json.loads(polys)
            if 0<len(ind)<=6:
                choices.append((entries[key].compress_size,key,ind))
    choices.sort(key=lambda x:x[0])
    cap=min(len(choices),480)
    print("Kyoto available",len(choices),"selected MB",sum(v[0] for v in choices[:cap])//1000000,flush=True)

    def load(item):
        n,k,individuals=item
        z=entries[k]
        m=meta[k]
        dest=ROOT/"images"/("kyotooid_"+k+".jpg")
        try:
            cached=TMP/(k+".json")
            if cached.exists() and dest.exists():
                return unify.read(cached)
            data=get(fs.KYOTO,(z.header_offset,z.header_offset+n+256))
            with Image.open(io.BytesIO(fs.member(z,data))) as im:
                w,h=im.size
                if min(w,h)<250 or im.getexif().get(274,1)!=1:
                    return
                boxes=[]
                for segments in individuals:
                    pts=[p for segment in segments for p in segment['segment']]
                    xs,ys=zip(*pts)
                    l,t,r,b=max(min(xs),0),max(min(ys),0),min(max(xs),w),min(max(ys),h)
                    if min((r-l)/w,(b-t)/h)<.01:
                        return
                    boxes.append([(l+r)/(2*w),(t+b)/(2*h),(r-l)/w,(b-t)/h])
                if len(unify.dedup_boxes(boxes,.8))!=len(boxes):
                    return
                im.draft("RGB",(1280,1280))
                im=im.convert("RGB")
                im.thumbnail((1280,1280),Image.Resampling.LANCZOS)
                im.save(dest,quality=94)
            row=dict(uid="kyotooid_"+k,source="kyoto_oid",key=k,group="kyotooid:"+k,
                     species="unspecified",context="openimages_macaque",annotation="MacaquePose",
                     contributor=unify.contributor_hash(m["Author"],k),license=m["License"],
                     reference=m["OriginalLandingURL"],credit=m["Author"],boxes=boxes)
            cached.write_text(json.dumps(row))
            return row
        except HTTPError as e:
            if e.code in (429,503):
                raise
        except (OSError,ValueError):
            return
    selected=[]
    TMP.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(4) as executor:
        for start in range(0,cap,20):
            selected.extend(x for x in executor.map(load,choices[start:min(start+20,cap)]) if x)
            if start+20>=cap:
                (ROOT/"kyoto.json").write_text(json.dumps(selected))
            print("Kyoto",start,len(selected),flush=True)


def farms():
    """Use new, spaced blocks that avoid previously sampled AgriField rows."""
    prefix="https://datasets-server.huggingface.co/"
    info="https://huggingface.co/datasets/dtu-pcas/AgriField-40K"
    pool=[]
    def load(item):
        i,url=item
        dest=ROOT/"images"/f"farm6_{i:05}.jpg"
        try:
            if not dest.exists():
                with Image.open(io.BytesIO(get(url))) as im:
                    im=im.convert("RGB")
                    if min(im.size)<256 or im.getexif().get(274,1)!=1:
                        return
                    im.save(dest,quality=94)
            return dict(uid=dest.stem,key=f"{i:05}.jpg",group=f"af_blk:{i//12}",
                        source="field",context="agricultural",species="unspecified",boxes=[],
                        annotation="background candidate",reference=info,credit="dtu-pcas",
                        license=unify.TERMS["field"])
        except HTTPError as e:
            if e.code in (429,503):
                raise
        except OSError:
            return
    avoid={int(re.sub(r"\D","",Path(r["key"]).stem))//12 for r in previous() if r["source"]=="field"}
    with ThreadPoolExecutor(5) as pooler:
        for n in range(500,31000,1250):
            url=prefix+f"rows?dataset=dtu-pcas%2FAgriField-40K&config=default&split=train&length=100&offset={n}"
            batch=[]
            for row in json.loads(get(url))["rows"][::5]:
                i=int(row["row_idx"])
                src=row["row"]["image"]["src"]
                if i//12 not in avoid and src.startswith(prefix+"cached-assets/dtu-pcas/AgriField-40K/"):
                    batch.append((i,src))
            pool.extend(r for r in pooler.map(load,batch) if r)
            (ROOT/"farm.json").write_text(json.dumps(pool))
            print("Agricultural images",len(pool),flush=True)


def rural():
    """Extra livestock, wildlife and outdoor backgrounds absent from local holdouts."""
    sources=ROOT.parent/"openimages"
    used={Path(r["key"]).stem for r in previous()} | {p.stem.removeprefix("oid_") for p in (sources/"images").glob("*.jpg")}
    used.update(r["key"] for r in unify.read(ROOT/"oid.json"))
    held={r.get("contributor") for r in previous() if r["split"]!="train"}
    meta,classes={},{}
    with (sources/"csv/classes.csv").open(encoding="utf8") as f:
        classes=dict(csv.reader(f))
    maxima={"Goat":80,"Cattle":80,"Sheep":60,"Bird":80,"House":80,"Porch":50,"Chicken":50,
            "Squirrel":75,"Deer":50,"Pig":45,"Horse":50,"Raccoon":40}
    ban=set()
    choices={}
    for split in ("test","val"):
        for key in ("rot","human","bbox"):
            with (sources/f"csv/{split}_{key}.csv").open(encoding="utf8",newline="") as f:
                for r in csv.DictReader(f):
                    k=r["ImageID"]
                    if key=="rot":
                        c=unify.contributor_hash(r["Author"],k)
                        if k in used and split=="test":
                            held.add(c)
                        if k not in used and r["Author"] and r["License"].rstrip("/").endswith("/by/2.0") and r["Rotation"] in ("0","0.0"):
                            meta[k]=(r["Author"],c,r["OriginalLandingURL"],split)
                        continue
                    tag=classes.get(r["LabelName"])
                    if tag=="Monkey" and r["Confidence"]!="0":
                        ban.add(k)
                    if key=="bbox" and tag in maxima and r["IsDepiction"]=="0" and r["IsInside"]=="0":
                        choices.setdefault(k,tag)
    counts=Counter()
    credits=Counter()
    rows=[]
    for k,tag in sorted(choices.items(),reverse=True):
        if k in ban or k not in meta or counts[tag]>=maxima[tag]:
            continue
        auth,c,ref,split=meta[k]
        if c in held or credits[c]>=4:
            continue
        counts[tag]+=1
        credits[c]+=1
        rows.append(dict(uid="oid_"+k,key=k,source="openimages",group="oid:"+k,context="distractor_"+tag.lower(),
                         species="unspecified",credit=auth,contributor=c,reference=ref,license="CC BY 2.0",
                         annotation="background candidate",boxes=[],oid_split="validation" if split=="val" else split))
    print(counts,flush=True)
    collect("rural",rows,8)


def main():
    if sys.argv[1]=="rural":
        rural()
        return
    if sys.argv[1]=="farm":
        farms()
        return
    if sys.argv[1]=="kyoto":
        kyoto_pool()
        return
    if sys.argv[1]=="oid":
        collect("oid",oid_pool(),10)
        return
    if sys.argv[1]=="wcs":
        collect("wcs",wcs_pool())
    elif sys.argv[1]=="index":
        index()


if __name__=="__main__":
    main()
