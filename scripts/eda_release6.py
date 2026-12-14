"""Recompute aggregate image, annotation and distribution checks without writing raw IDs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import eda_release4 as eda
import release6 as rel
import unify
from train_stage1 import balance_filtered_training


def dashboard(report):
    data = report["splits"]
    train = data["train"]
    old = report["release5_training"]
    delta = data["added"]
    paper = "#f5f5ed"
    ink,muted,green,gold = "#113630","#4c6864","#087767","#e3aa46"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="884" viewBox="0 0 1200 884" role="img" aria-labelledby="t d">',
             '<title id="t">Pokhara dataset release 6</title>',
             '<desc id="d">Monkey and background training counts, new image sources, scale and light coverage.</desc>']
    def rect(x,y,w,h,c,rad=0):
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}"/>')
    def label(x,y,text,size=17,color=ink,weight=400,align="start"):
        lines.append(f'<text x="{x}" y="{y}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(text))}</text>')
    rect(0,0,1200,884,paper)
    label(46,44,"POKHARA    /    MONKEY DETECTION                                      DATASET REPORT     06",16,green,700)
    label(46,98,"Training images are evenly split",42,ink,700)
    label(46,132,"One detection class. Evaluation excludes shared photographers, flagged rotations and suspect labels.",19,muted)
    for i,(name,n) in enumerate([("Unified images",data["all"]["images"]),("New monkey images",delta["positives"]),
                                ("New backgrounds",delta["backgrounds"]),("New monkey boxes",delta["boxes"])]):
        x=46+i*279
        rect(x,158,267,109,"white",12)
        label(x+17,190,name,17,muted)
        label(x+17,244,f"{n:,}",39,ink,700)
    rect(46,287,1103,235,"white",12)
    label(66,326,"Training composition",23,ink,700)
    rect(686,313,15,15,green,3)
    label(709,326,"Monkey present",16,muted)
    rect(894,313,15,15,gold,3)
    label(917,326,"Background",16,muted)
    for i,(name,d) in enumerate([("Release 5",old),("Release 6",train),("Without legacy images",data["stage1"])]):
        y=358+i*54
        label(66,y+19,name,17)
        share=d["positives"]/d["images"]
        rect(278,y,534*share,24,green)
        rect(278+534*share,y,534*(1-share),24,gold)
        label(833,y+19,f"{d['positives']:,}  /  {d['backgrounds']:,}",17,ink,600)
        label(1126,y+19,f"{share:.1%} positive",16,muted,400,"end")
    rect(46,542,533,270,"white",12)
    rect(599,542,550,270,"white",12)
    label(66,582,"New training images by source",21,ink,700)
    sources={"oid":"Intruder / Open Images","wcs":"WCS camera traps","kyoto":"MacaquePose","obs":"iNaturalist","farm":"AgriField-40K","rural":"Open Images outdoors"}
    groups=report["new_by_pool"]
    for i,(tag,count) in enumerate(sorted(groups.items(),key=lambda pair:-pair[1])):
        y=609+32*i
        label(66,y+11,sources[tag],15)
        rect(258,y,229,12,"#e2ede8",3)
        rect(258,y,229*count/max(groups.values()),12,green,3)
        label(555,y+11,f"{count:,}",16,ink,600,"end")
    label(621,582,"Training coverage",21,ink,700)
    for x,s in [(1005,"Release 5"),(1125,"Release 6")]:
        label(x,617,s,15,muted,600,"end")
    pairs=[("Small boxes under 1% of frame",old["below_1pct"],report["summary"]["splits"]["train"]["below_1pct"]),
           ("Boxes under 32 px at 640",report["previous_small32"],small32(train)),
           ("Dark monkey images",report["previous_dark"],train["photometrics"]["positives"]["dark_below_55"]),
           ("Boxes in outer 15% margin",str(report["previous_border"])+"%",str(train["spatial_distribution"]["outer_15pct_margin_share"])+"%"),
           ("Draft images",old["drafts"],train["annotations"].get("draft",0))]
    for i,(title,a,b) in enumerate(pairs):
        y=650+33*i
        label(621,y,title,16)
        label(1005,y,a,16,muted,400,"end")
        label(1125,y,b,17,green,700,"end")
    label(46,850,"Counts describe this dataset. Municipal performance still requires independent footage from Pokhara cameras.",17,muted)
    lines.append("</svg>")
    result="\n".join(lines)+"\n"
    ET.fromstring(result)
    return result


def small32(split):
    bands=split["box_geometry"]["apparent_height_px_letterboxed"]["640"]
    return bands["lt_16"]+bands["16_to_31"]


def audit(root):
    old=unify.read(Path("docs/eda-release-5-deep.json"))["splits_deep"]["train"]
    rows=list(unify.records(root/"manifest.jsonl"))
    added=[r for r in rows if r.get("release")==6]
    if not added or any(r["split"]!="train" for r in added):
        raise ValueError("Run on a release 6 dataset only")
    prior=list(unify.records((rel.PREVIOUS if rel.PREVIOUS.exists() else unify.ACTIVE)/"manifest.jsonl"))
    meta=rel.test_metadata(prior)
    expected,excluded=rel.audit_previous(prior,meta,unify.read(rel.QUARANTINE))
    if [r for r in rows if r.get("release")!=6]!=expected:
        raise ValueError("Baseline record changed")
    rel.check_accounts(rows,meta)
    unify.validate(rows)
    if unify.dedup(rows)[1]:
        raise ValueError("Duplicates")
    summary=unify.summary(rows)
    if summary!=unify.read(root/"eda.json"):
        raise ValueError("Stale metrics")
    eda.UNIFIED=root
    with ThreadPoolExecutor(5) as pool:
        for r,(luma,std,mono) in zip(rows,pool.map(eda.image_photometrics,rows)):
            r.update(_luma=luma,_std=std,_mono=mono)
    groups={s:[r for r in rows if r["split"]==s] for s in unify.SPLITS}
    groups.update(added=added,all=rows,default=[r for r in rows if r["split"]!="research"])
    groups["stage1"]=balance_filtered_training([r for r in groups["train"] if r["source"]!="legacy"])
    splits={k:eda.analyze_split(v) for k,v in groups.items()}
    for name in ["stage1","train"]:
        if splits[name]["positives"]!=splits[name]["backgrounds"]:
            raise ValueError("Unbalanced "+name)
    if any(splits[s]["annotations"].get("draft",0) for s in ("valid","test")):
        raise ValueError("Unreviewed holdout annotations")
    high_iou=sum(unify.box_iou(a,b)>.8 for r in rows for i,a in enumerate(r["boxes"]) for b in r["boxes"][i+1:])
    if high_iou:
        raise ValueError("High overlap")
    audit=unify.read(root/"duplicates.json")
    if audit["quarantine"]!=excluded:
        raise ValueError("Quarantine log changed")
    report=dict(release=6,summary=summary,splits=splits,
                new_by_pool=Counter(r["pool"] for r in added),
                new_sources_by_label={key:Counter(r["pool"] for r in added if bool(r["boxes"])==flag)
                                      for key,flag in [("positive",True),("background",False)]},
                added_tagged=unify.species_proportions(added),
                stage1_tagged=unify.species_proportions(groups["stage1"]),
                release5_training=unify.read(Path("docs/eda-release-5.json"))["splits"]["train"],
                previous_small32=small32(old),previous_dark=old["photometrics"]["positives"]["dark_below_55"],
                previous_border=old["spatial_distribution"]["outer_15pct_margin_share"],
                checks=dict(prior_records_preserved=len(expected),overlaps_above_80pct=high_iou,
                            previous_exclusions=Counter(r["reason"] for r in excluded),
                            excluded_by_split=Counter(r["split"] for r in excluded),
                            net_images=len(rows)-len(prior),
                            net_positives=splits["all"]["positives"]-sum(bool(r["boxes"]) for r in prior),
                            rejected=Counter(r["reason"] for r in audit["filtered"]),
                            spare_backgrounds=len(audit["unused_backgrounds"]),
                            reviewed_pool=sum(1 for _ in rel.read_rows()),screened_in=len(unify.read(rel.REVIEW)),
                            very_low_contrast={k:sum(r["_std"]<10 for r in groups[k]) for k in ("train","valid","test","added")}))
    svg=dashboard(report)
    shutil.copyfile(root/"eda.json",Path("docs/eda-release-6.json"))
    Path("docs/eda-release-6-deep.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    Path("docs/eda-release-6.svg").write_text(svg,encoding="utf8")
    print("Verified EDA",report["new_sources_by_label"],report["checks"],flush=True)


if __name__=="__main__":
    audit(rel.STAGE if "--stage" in sys.argv else unify.ACTIVE)
