"""Offline browser for the licensed photo downloads, including unused candidates."""
import json
from pathlib import Path

from field_review import catalog, IMAGES, ROOT

HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Source photos | Pokhara monkey detection</title>
<style>
body{background:#f3f5ef;color:#162f2a;font:16px/1.5 system-ui;margin:3vw auto;width:94%;max-width:1440px}
h1{margin:.2em 0;letter-spacing:-.04em}a,small{color:#29594b}p{max-width:88ch}
select,button{background:white;border:1px solid #b9cbc2;border-radius:6px;padding:9px;color:inherit;font:inherit}
button{cursor:pointer;background:#164f44;color:white}button:disabled{opacity:.45}
nav{display:flex;gap:.6em;flex-wrap:wrap;align-items:center;margin:18px 0}
output{margin-right:auto}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(290px,100%),1fr));gap:18px}
article{background:white;border-radius:10px;overflow:hidden;border:1px solid #d6dfd7}
img{display:block;width:100%;height:236px;object-fit:contain;background:#122621}
article div{padding:14px;overflow-wrap:anywhere}small{display:block}
</style>
<a href="../../unified/review.html">Open unified dataset with boxes</a> &nbsp; / &nbsp;
<a href="../conservation/primat/">PriMAT sampled frames</a> &nbsp; / &nbsp;
<a href="../../review/pokhara/">Pokhara originals for inspection</a>
<h1>Downloaded source photos</h1>
<p>Click a photo to open the saved JPEG or follow its credit to the publisher. Search areas and species come from source records.
Review-only images may show unrelated subjects, duplicate scenes or unboxed animals. Never use them as automatic negatives.</p>
<nav><select id="status" aria-label="Use"><option value="">All uses</option></select>
<select id="region" aria-label="Search area"><option value="">All areas</option></select>
<select id="species" aria-label="Species"><option value="">All species tags</option></select>
<select id="source" aria-label="Source"><option value="">All sources</option></select>
<output id="count"></output><button id="prev">Previous</button><button id="next">Next</button></nav>
<main id="cards"></main>
<script>
const rows=__ROWS__, el=id=>document.getElementById(id), size=24
const fields=['status','region','species','source']
let start=0
for (let key of fields){
 for (const value of [...new Set(rows.map(r=>r[key]))].sort()) el(key).add(new Option(value,value))
 el(key).onchange=()=>{start=0;render()}
}
function card(r){
 const article=document.createElement('article'), photo=document.createElement('a')
 const img=document.createElement('img'), div=document.createElement('div')
 img.alt=r.species+' '+r.key;img.loading='lazy';img.src='images/'+encodeURIComponent(r.key)+'.jpg'
 photo.href=img.src;photo.append(img)
 const info=document.createElement('small'), src=document.createElement('a')
 info.textContent=r.region+' / '+r.status+' / '+r.license
 src.textContent=r.credit
 if(/^https:\\/\\//.test(r.reference))src.href=r.reference
 div.append(r.species,info,src)
 article.append(photo,div);return article
}
function render(){
 const found=rows.filter(r=>fields.every(k=>!el(k).value||el(k).value===r[k]))
 el('count').textContent=found.length?(start+1)+' to '+Math.min(start+size,found.length)+' of '+found.length:'No matches'
 el('prev').disabled=!start;el('next').disabled=start+size>=found.length
 el('cards').replaceChildren(...found.slice(start,start+size).map(card))
}
el('prev').onclick=()=>{start-=size;render()}
el('next').onclick=()=>{start+=size;render()}
render()
</script></html>"""


def write_gallery(folder):
    used = {r["key"]:r["split"] for r in map(json.loads,(folder/"manifest.jsonl").read_bytes().splitlines())
            if r["uid"].startswith("field4_")}
    meta = catalog()
    cards = []
    for path in sorted(IMAGES.glob("*.jpg")):
        m = meta[path.stem]
        row = {k:m[k] for k in ("key","region","species","credit","reference","license","source")}
        row["status"] = used.get(path.stem, "Review only")
        cards.append(row)
    cards.sort(key=lambda r:(r["region"]!="Kaski search area",r["region"]!="Nepal",r["status"]=="Review only"))
    encoded = json.dumps(cards,separators=(",",":")).replace("<","\\u003c")
    (ROOT/"catalog.html").write_text(HTML.replace("__ROWS__",encoded),encoding="utf8")
    print(len(cards),"source photos,",len(used),"in the unified dataset")


if __name__=="__main__":
    write_gallery(Path("data/unified"))
