"""Numbered local contact sheets. IDs are stable within the frozen source lists."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from fetch_release6 import ROOT, TMP
from unify import read


def sheet(name,start,rows):
    out=TMP/f"{name}-{start}.jpg"
    if out.exists():
        return
    w,h=116,90
    canvas=Image.new("RGB",(w*10,h*((len(rows)+9)//10)))
    for j,r in enumerate(rows):
        path=ROOT/"images"/(r["uid"]+".jpg")
        if not path.is_file():
            continue
        with Image.open(path) as img:
            img.draft("RGB",(w,h))
            img=img.convert("RGB")
            img.thumbnail((w,h))
            a,b=img.size
            draw=ImageDraw.Draw(img)
            for x,y,bw,bh in r["boxes"]:
                draw.rectangle([(x-bw/2)*a,(y-bh/2)*b,(x+bw/2)*a,(y+bh/2)*b],outline="#ffff44")
            canvas.paste(img,((j%10)*w+(w-a)//2,(j//10)*h+(h-b)//2))
        ImageDraw.Draw(canvas).text(((j%10)*w,(j//10)*h),str(j),fill="white",stroke_width=1,stroke_fill="black")
    canvas.save(out,quality=88)


if __name__=="__main__":
    TMP.mkdir(parents=True,exist_ok=True)
    for arg in sys.argv[1:]:
        name,_,stop=arg.partition(":")
        rows=read(ROOT/(name+".json"))
        for i in range(0,int(stop) if stop else len(rows),100):
            sheet(name,i,rows[i:i+100])
        print(name,"done")
