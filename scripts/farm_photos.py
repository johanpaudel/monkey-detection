"""Collect field observations whose descriptions explicitly mention farms or fields."""
from pathlib import Path
from urllib.request import urlopen
import json
from PIL import Image
from io import BytesIO

ROOT = Path("data/review/farms")
OBSERVATIONS = [305957932, 318468248, 410064211, 135332838, 414920750]


def collect():
    ROOT.mkdir(parents=True,exist_ok=True)
    records = []
    for obs in OBSERVATIONS:
        with urlopen(f"https://api.inaturalist.org/v1/observations/{obs}",timeout=60) as response:
            row = json.load(response)["results"][0]
        for photo in row["photos"]:
            if photo["license_code"] not in {"cc-by","cc-by-nc","cc0"}:
                continue
            url = photo["url"].replace("/square.", "/large.")
            if not url.startswith(("https://inaturalist-open-data.s3.amazonaws.com/photos/", "https://static.inaturalist.org/photos/")):
                continue
            dest = ROOT / (str(photo["id"])+".jpg")
            with urlopen(url,timeout=60) as resp:
                im = Image.open(BytesIO(resp.read())).convert("RGB")
                im.save(dest,quality=95)
            records.append(dict(source=row["uri"],file=dest.name,license=photo["license_code"],
                                credit=photo["attribution"],species=row["taxon"]["name"]))
        (ROOT/"credits.json").write_text(json.dumps(records,indent=2))
    print(len(records),"photographs")


if __name__ == "__main__":
    collect()
