"""Propose boxes for manual inspection. A failed prediction is never a negative."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from field_collection import ROOT, IMAGES, read

PRED = ROOT/"boxes.json"
PREVIEWS = Path("data/cache/field_review")
SOURCES = ["inat","regional","temples","night","sites"]


def catalog():
    metadata = {}
    for stem in SOURCES:
        path = ROOT/(stem+".json")
        if path.exists():
            metadata.update(read(path))
    return metadata


def predict(minutes):
    from ultralytics import YOLOWorld
    import torch
    torch.set_num_threads(4)
    model = YOLOWorld("models/yolov8s-worldv2.pt")
    model.set_classes(["monkey","macaque","langur"])
    stop = time.monotonic()+minutes*60
    cached = read(PRED) if PRED.exists() else {}
    while True:
        files = [f for f in sorted(IMAGES.glob("*.jpg")) if f.stem not in cached and time.time()-f.stat().st_mtime>1]
        if files:
            for offset in range(0,len(files),4):
                paths = files[offset:offset+4]
                for result,path in zip(model.predict([str(p) for p in paths],imgsz=736,conf=.09,iou=.45,agnostic_nms=True,verbose=False),paths):
                    objects = []
                    for box in result.boxes:
                        x,y,w,h = map(float,box.xywhn[0])
                        if w*result.orig_shape[1]<5 or h*result.orig_shape[0]<5:
                            continue
                        w,h = min(w,1), min(h,1)
                        objects.append([max(w/2,min(x,1-w/2)),max(h/2,min(y,1-h/2)),w,h,float(box.conf[0])])
                    cached[path.stem] = dict(objects=objects,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                PRED.with_suffix(".tmp").write_text(json.dumps(cached))
                PRED.with_suffix(".tmp").replace(PRED)
            print(len(cached),"processed",sum(bool(v["objects"]) for v in cached.values()),"with proposals",flush=True)
        if time.monotonic()>=stop or (ROOT/"stop_review").exists():
            break
        time.sleep(6)


def sheets():
    PREVIEWS.mkdir(exist_ok=True,parents=True)
    metadata = catalog()
    boxes = read(PRED)
    index = PREVIEWS/"index.json"
    order = read(index) if index.exists() else []
    order.extend(key for key in boxes if key in metadata and key not in order)
    index.write_text(json.dumps(order))
    for start in range(0,len(order),48):
        target = PREVIEWS/f'{start}.jpg'
        if start+48<len(order) and target.exists() and (PREVIEWS/f'{start+48}.jpg').exists():
            continue
        batch = order[start:start+48]
        img = Image.new("RGB",(8*192,((len(batch)+7)//8)*144))
        for j,key in enumerate(batch):
            with Image.open(IMAGES/(key+".jpg")) as src:
                tile = src.resize((192,144))
            draw = ImageDraw.Draw(tile)
            for x,y,w,h,score in boxes[key]["objects"]:
                draw.rectangle(((x-w/2)*192,(y-h/2)*144,(x+w/2)*192,(y+h/2)*144),outline="yellow" if score>=.20 else "cyan")
            row = metadata[key]
            symbol = {"lowlight_candidate":"N","farm_candidate":"F","settlement_candidate":"S"}.get(row["context"],"")
            draw.text((1,0),str(j+start)+symbol,fill="white",stroke_width=2,stroke_fill="black")
            img.paste(tile,((j%8)*192,(j//8)*144))
        img.save(target,quality=92)
    print("Indexed",len(order),"images. Missing source rows",set(boxes)-set(order))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes",type=float,default=0)
    parser.add_argument("--sheets",action="store_true")
    args = parser.parse_args()
    if args.sheets:
        sheets()
    else:
        predict(args.minutes)
