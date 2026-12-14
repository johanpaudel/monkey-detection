"""Make a local, offline, read-only viewer. No server or external JavaScript."""
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pokhara · Monkey dataset review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5ef;color:#162f2a;font:16px/1.45 system-ui,sans-serif}
main{width:min(1480px,94%);margin:32px auto}h1{font-size:clamp(25px,4vw,42px);margin:6px 0;letter-spacing:-.04em}
small{font-size:13px;color:#42605b}header small{text-transform:uppercase;letter-spacing:.12em;font-weight:700}
.filters,#summary,nav{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin:20px 0}
label,#summary div{flex:1;min-width:148px;font-size:14px}
select,button{border:1px solid #b9cbc2;background:#fff;border-radius:7px;padding:10px;font:inherit;color:inherit}
select{display:block;width:100%;margin-top:5px}button{cursor:pointer;background:#164f44;color:white}
button:disabled{opacity:.45;cursor:auto}button:hover:not(:disabled){background:#207865}button:focus-visible,select:focus-visible{outline:3px solid #ef9529}
#summary div{background:#deebe1;border-radius:10px;padding:12px 18px}b{display:block;font-size:26px;letter-spacing:-.04em}
#gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,318px),1fr));gap:18px}
article{background:white;border-radius:10px;overflow:hidden;border:1px solid #d6dfd7}
svg{width:100%;height:255px;background:#122621;display:block}
article div{padding:12px 15px;overflow-wrap:anywhere}nav{align-items:center}
nav span{margin-right:auto}p{max-width:92ch}dialog{border:none;width:min(96%,1400px);background:#fff;border-radius:12px}
dialog::backdrop{background:#101f1dd9}dialog svg{height:76vh}dialog div{margin-top:8px;overflow-wrap:anywhere}
#gallery button{background:transparent;color:inherit;padding:0;border:0;width:100%;text-align:left}
#gallery button:hover{background:#d9ece1}#gallery button:focus-visible{outline-offset:-4px}
</style>
<main>
<header><small>Pokhara &nbsp; / &nbsp; Private development dataset &nbsp; / &nbsp; 03</small>
<h1>Monkey detection review</h1>
<p>Select an image to inspect its boxes and attribution. Counts measure images and annotations. A small box occupies less than 1% of its frame. Research records are outside the default configuration.</p></header>
<div class="filters">
<label>Partition<select id="split"><option value="">All records</option><option value="default">Default splits</option>
<option>train</option><option>valid</option><option>test</option><option>research</option></select></label>
<label>Source<select id="source"><option value="">All sources</option></select></label>
<label>Species tag<select id="species"><option value="">All tags</option></select></label>
<label>Coverage<select id="coverage"><option value="">All scenes</option>
<option value="added6">New in release 6</option><option value="positive6">New monkey images</option>
<option value="negative6">New backgrounds</option>
<option value="positive">Monkeys only</option><option value="added5">New in release 5</option><option value="added">New in release 4</option>
<option value="cameras">Nepal camera traps</option><option value="temples">Nepal temple sites</option>
<option value="kaski">Wider Kaski search</option><option value="dark">Night photos with monkeys</option>
<option value="ploughed">Monkeys in ploughed field</option>
<option value="draft">Draft annotations</option><option value="tiny">Small targets</option>
<option value="night">Night candidates</option><option value="farm">Field and farm</option>
<option value="local">Pokhara vicinity</option><option value="empty">Backgrounds</option>
<option value="multi">Multiple monkeys</option></select></label>
<button id="reset">Reset</button></div>
<section id="summary" aria-live="polite"></section>
<nav><span id="position"></span><button id="back">Previous</button><button id="next">Next</button></nav>
<section id="gallery"></section></main>
<dialog id="viewer"><form method="dialog"><button>Close</button></form><div id="detail"></div></dialog>
<script type="application/json" id="records">__RECORDS__</script>
<script>
const el=id=>document.getElementById(id), all=JSON.parse(el('records').textContent)
const filters=['split','source','species','coverage'], size=18
let page=0
for (const id of ['source','species']){
  for(const v of [...new Set(all.map(r=>r[id]))].sort()) el(id).add(new Option(v,v))
}
function matches(r,s,src,tag,c){
 if(s==='default'?r.split==='research':s&&r.split!==s) return false
 if((src&&src!==r.source)||(tag&&tag!==r.species))return false
 return !c||({draft:r.annotation==='draft',tiny:r.small>0,night:r.context.startsWith('night'),
 positive:r.boxes.length>0,added:r.release===4,added5:r.release===5,added6:r.release===6,
 positive6:r.release===6&&r.boxes.length>0,negative6:r.release===6&&!r.boxes.length,cameras:r.context==='camera_series',
 temples:!!r.site,kaski:r.region==='Kaski search area',dark:r.context==='night_visible',
 ploughed:r.context==='ploughed_field',
 farm:['crop','field'].includes(r.source)||r.context==='farms'||/farm|field|crop/.test(r.context),local:r.region==='Pokhara vicinity',
 empty:!r.boxes.length,multi:r.boxes.length>1})[c]
}
function show(r,expanded){
 const obj=document.createElement(expanded?'section':'button')
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
 const w=r.width,h=r.height
 svg.setAttribute('viewBox','0 0 '+w+' '+h)
 function shape(tag,attrs){
   const node=document.createElementNS(svg.namespaceURI,tag)
   for(const [a,v] of Object.entries(attrs))node.setAttribute(a,v)
   svg.append(node)
 }
 shape('image',{href:r.split+'/images/'+encodeURIComponent(r.uid)+'.jpg',width:w,height:h})
 for(const [x,y,a,b] of r.boxes){
   shape('rect',{x:(x-a/2)*w,y:(y-b/2)*h,width:a*w,height:b*h,fill:'none',
     stroke:r.annotation==='draft'?'#ffdb50':'#38ffcd','stroke-width':2,'vector-effect':'non-scaling-stroke'})
 }
 const meta=document.createElement('div')
 meta.textContent=[r.species,r.split,r.annotation==='draft'?'Draft':r.source].join(' · ')
 const notes=document.createElement('small')
 notes.textContent=[r.context,r.region,r.boxes.length+' boxes',w+' × '+h].filter(Boolean).join(' · ')
 meta.append(document.createElement('br'),notes)
 if(expanded){
   const info=document.createElement('p')
   info.textContent=[r.uid,r.credit,r.license,r.reference].filter(Boolean).join(' · ')
   meta.append(info)
 }else obj.onclick=()=>{el('detail').replaceChildren(show(r,true));el('viewer').showModal()}
 obj.append(svg,meta)
 return obj
}
function render(){
 const query=filters.map(id=>el(id).value)
 const rows=all.filter(r=>matches(r,...query))
 const count=rows.length, start=page*size
 const sum=f=>rows.reduce((n,r)=>n+f(r),0)
 const cards=[['Images',count],['With monkeys',sum(r=>Number(r.boxes.length>0))],
 ['Backgrounds',sum(r=>Number(!r.boxes.length))],['Boxes',sum(r=>r.boxes.length)],
 ['Small boxes',sum(r=>r.small)],['Draft images',sum(r=>Number(r.annotation==='draft'))]]
 el('summary').replaceChildren(...cards.map(([name,n])=>{
   const d=document.createElement('div'), b=document.createElement('b')
   b.textContent=n.toLocaleString('en-US');d.append(b,name);return d
 }))
 el('position').textContent=count?(start+1)+'–'+Math.min(count,start+size)+' of '+count:'No matching images'
 el('back').disabled=!page;el('next').disabled=start+size>=count
 el('gallery').replaceChildren(...rows.slice(start,start+size).map(r=>{
  const a=document.createElement('article');a.append(show(r,false));return a
 }))
}
for(const id of filters)el(id).onchange=()=>{page=0;render()}
el('reset').onclick=()=>{for(const id of filters)el(id).selectedIndex=0;page=0;render()}
el('back').onclick=()=>{page--;render()}
el('next').onclick=()=>{page++;render()}
render()
</script></html>"""


def write_page(folder):
    rows = []
    fields = ("uid","split","source","context","region","annotation","reference","credit",
              "license","width","height","boxes","release","site")
    with (folder/"manifest.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads, f):
            row = {k:r.get(k) for k in fields}
            row["species"] = r["species"] if r["boxes"] else "Background candidate"
            row["small"] = sum(w*h < .01 for _,_,w,h in r["boxes"])
            rows.append(row)
    rows.sort(key=lambda r:(r["region"]!="Pokhara vicinity",r["annotation"]!="draft",r["uid"]))
    data = json.dumps(rows,separators=(",",":")).replace("<","\\u003c")
    page = PAGE
    if any(r.get("release")==6 for r in rows):
        page = page.replace("03</small>","06</small>").replace(
            "</header>",'<a href="../raw/field_collection/catalog.html">Browse release 4 source photos</a></header>')
    elif any(r.get("release")==5 for r in rows):
        page = page.replace("03</small>","05</small>").replace(
            "</header>",'<a href="../raw/field_collection/catalog.html">Browse the new source photos</a></header>')
    elif any(r.get("release")==4 for r in rows):
        page = page.replace("03</small>","04</small>").replace(
            "</header>",'<a href="../raw/field_collection/catalog.html">Browse the new source photos</a></header>')
    (folder/"review.html").write_text(page.replace("__RECORDS__",data),encoding="utf8")


if __name__=="__main__":
    write_page(Path("data/unified"))
