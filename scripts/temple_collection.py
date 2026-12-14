"""Additional CC images from the two Kathmandu temple sites and Nepal Commons searches."""
import html
import json
import re
from urllib.parse import urlencode

import time
import io
import http.client
from urllib.parse import urlsplit
from PIL import Image, ImageOps
from field_collection import ROOT, IMAGES, already, api

CATEGORIES = ["Macaca mulatta in Swayambhunath","Macaca mulatta in Pashupatinath",
              "Macaca assamensis in Nepal","Semnopithecus schistaceus in Nepal",
              "Primates in Nepal"]
SEARCH = ['"Pokhara" (macaque OR langur OR monkey)', '"Nepal" "rhesus macaque"',
          '"Nepal" "langur"', '"Nepal" "assamese macaque"',
          '"Macaca mulatta" (crop OR maize OR paddy OR farmland OR field OR rooftop OR "camera trap")',
          '"Semnopithecus schistaceus" (crop OR maize OR paddy OR farmland OR field OR village)',
          '"Macaca assamensis" (crop OR maize OR paddy OR farmland OR field OR village)']


def clean(value):
    return html.unescape(re.sub(r"<[^>]*>", "", value)).strip()


def gather():
    out = {}
    _, _, seen = already()
    for term in CATEGORIES+SEARCH:
        params = dict(action="query",prop="imageinfo",iiprop="url|size|extmetadata",
                      iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl|ImageDescription",
                      iiurlwidth=960,format="json")
        if term in CATEGORIES:
            params.update(generator="categorymembers",gcmtitle="Category:"+term,gcmnamespace=6,gcmlimit=50)
        else:
            params.update(generator="search",gsrsearch=term,gsrnamespace=6,gsrlimit=50)
        try:
            pages = {}
            for _ in range(6):
                batch = api("https://commons.wikimedia.org/w/api.php?"+urlencode(params))
                pages.update({k:p for k,p in batch.get("query",{}).get("pages",{}).items() if p.get("imageinfo")})
                if "continue" not in batch or term not in CATEGORIES:
                    break
                params.update(batch["continue"])
        except (OSError, ValueError) as e:
            print("Query failed",term,e,flush=True)
            continue
        for p in pages.values():
            title = p["title"]
            if not title.lower().endswith((".jpg",".jpeg",".png",".webp")):
                continue
            info = p["imageinfo"][0]
            ext = info["extmetadata"]
            lic = ext.get("LicenseShortName",{}).get("value","")
            if not re.match(r"^(CC BY(-SA)? [1-4]\.\d|CC0|Public domain)$",lic,re.I):
                continue
            ref = info["descriptionurl"]
            if ref in seen:
                continue
            seen.add(ref)
            url = info.get("thumburl",info["url"])
            if not url.startswith(("https://upload.wikimedia.org/","https://thumb.wikimedia.org/")):
                continue
            artist = clean(ext.get("Artist",{}).get("value",""))
            if not artist and lic not in ("CC0","Public domain"):
                continue
            text = title+" "+clean(ext.get("ImageDescription",{}).get("value",""))
            if term in SEARCH and not re.search(r"monkey|macaque|langur|macaca|semnopithecus",text,re.I):
                continue
            if re.search("taxiderm|skeleton|skull|illustration|drawing|statue|painting",title,re.I):
                continue
            sp = "unspecified"
            for name in ("Macaca mulatta","Macaca assamensis","Semnopithecus schistaceus"):
                if name.lower() in text.lower() or term.startswith(name):
                    sp = name
            if term in CATEGORIES[:2]:
                ctx = "Swayambhunath" if term==CATEGORIES[0] else "Pashupatinath"
            else:
                ctx = "commons_search"
            area = "Nepal" if term in CATEGORIES or re.search(r"\b(nepal|kathmandu|pokhara)\b",text,re.I) else "Range-wide"
            key = "commons_"+str(p["pageid"])
            out[key] = dict(source="wikimedia",key=key,context=ctx,reference=ref,
                observed=None,credit=artist or "Public domain",group=ref,region=area,
                species=sp,license=lic,license_url=ext.get("LicenseUrl",{}).get("value",""),
                url=url,title=title,search=term)
        print(term,len(pages),len(out),flush=True)
        (ROOT/"temples.json").write_text(json.dumps(out,indent=2))
    return out


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    data = gather()
    IMAGES.mkdir(exist_ok=True)
    # Thumb service only. Use a single paced worker and pause on server backoff.
    batch = sorted(data.values(),key=lambda r:(r["context"]=="commons_search",r["key"]))
    connection = http.client.HTTPSConnection("thumb.wikimedia.org", timeout=25)
    for i,row in enumerate(batch):
        if (IMAGES/(row["key"]+".jpg")).exists() or not row["url"].startswith("https://thumb.wikimedia.org/"):
            continue
        time.sleep(1.3)
        try:
            url = urlsplit(row["url"])
            connection.request("GET",url.path+"?"+url.query,headers={"User-Agent":"PokharaMonkeyResearch/1.0 (educational image dataset)"})
            response = connection.getresponse()
            if response.status in (403,429,503):
                print("Server backoff requested",response.status,response.getheader("Retry-After"),flush=True)
                break
            payload = response.read()
            if response.status != 200:
                print(row["key"],response.status,flush=True)
                continue
            with Image.open(io.BytesIO(payload)) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                if min(rgb.size)>=180:
                    rgb.thumbnail((1600,1600))
                    rgb.save(IMAGES/(row["key"]+".jpg"),quality=95)
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            print(row["key"],str(exc)[:100],flush=True)
        if i%20==0:
            print("Checked",i,flush=True)
    connection.close()
