"""Inventory research-only video labels and the unannotated photo archive."""
import configparser
import hashlib
import io
import json
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from statistics import median
from PIL import Image

data = Path("data/raw")
archive = data / "primat-eval.tar"
with archive.open("rb") as fh:
    digest = hashlib.md5()
    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
        digest.update(chunk)
if digest.hexdigest() != "49dcfd5b85658725982aef40aa0d5dfa":
    raise ValueError("PriMAT integrity check failed")

clips = {}
areas = []
with tarfile.open(archive) as t:
    videos = [i.name for i in t if i.isfile() and "/Videos/" in i.name and "/." not in i.name]
    for name in t.getnames():
        if not name.endswith("/seqinfo.ini"):
            continue
        root = name.rsplit("/", 1)[0]
        cfg = configparser.ConfigParser()
        cfg.read_string(t.extractfile(name).read().decode())
        meta = cfg["Sequence"]
        w, h = int(meta["imWidth"]), int(meta["imHeight"])
        rows = [list(map(float, line.split(","))) for line in
                t.extractfile(root + "/gt/gt.txt").read().decode().splitlines() if line.strip()]
        active = [r for r in rows if r[6] == 1]
        counts = Counter(int(r[0]) for r in active)
        areas.extend(r[4]*r[5]/(w*h) for r in active)
        clips[root.split("/")[-1]] = dict(frames=int(meta["seqLength"]), fps=int(meta["frameRate"]),
            resolution=[w,h], boxes=len(active), tracks=len({r[1] for r in active}),
            annotated_frames=len(counts), peak=max(counts.values()))
video = dict(files=len(videos), sequences=len(clips), frames=sum(c["frames"] for c in clips.values()),
             boxes=len(areas), median_area_pct=round(median(areas)*100, 2),
             below_one_pct=sum(a < .01 for a in areas), clips=clips)
dims, hashes = [], set()
with zipfile.ZipFile(data / "macaque.zip") as z:
    for name in z.namelist():
        raw = z.read(name)
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            dims.append(im.size)
        hashes.add(hashlib.sha256(raw).digest())
stills = dict(images=len(dims), unique_files=len(hashes), median_width=median(x for x,y in dims),
              median_height=median(y for x,y in dims))
out = dict(primat=video, unboxed=stills)
print(out)
research = data.parent / "research"
research.mkdir(exist_ok=True)
(research / "auxiliary.json").write_text(json.dumps(out, indent=2)+"\n")
