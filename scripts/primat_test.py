"""Download and extract the PriMAT test split for noncommercial evaluation only."""
import configparser
import hashlib
import io
import json
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen
from urllib.error import URLError

ROOT = Path("data/raw/conservation")
ARCHIVE = ROOT/"test-128222.tar"
URL = "https://data.goettingen-research-online.de/api/access/datafile/128222"
MD5 = "8ce53961394abd311c887eb614621eeb"
SIZE = 413776896


def segment(bounds):
    start, end = bounds
    path = ROOT/f"test-{start}.part"
    for attempt in range(6):
        pos = start + (path.stat().st_size if path.exists() else 0)
        if pos == end:
            return path
        try:
            request = Request(URL,headers={"Range":f"bytes={pos}-{end-1}"})
            with urlopen(request,timeout=70) as r:
                if r.status != 206 or r.headers["Content-Range"] != f"bytes {pos}-{end-1}/{SIZE}":
                    raise ValueError("Unexpected byte range")
                with path.open("ab") as fh:
                    while block := r.read(1024*128):
                        fh.write(block)
        except (URLError,OSError,EOFError) as e:
            print("retrying",pos,str(e)[:90],flush=True)
            sleep(2+attempt)
    if not path.exists() or path.stat().st_size != end-start:
        raise ValueError("Incomplete portion, rerun to resume")
    return path


def acquire():
    ROOT.mkdir(parents=True,exist_ok=True)
    if not ARCHIVE.exists():
        if (ROOT/"primat-test.tar").exists() and (ROOT/"primat-test.tar").stat().st_size == SIZE:
            archive = ROOT/"primat-test.tar"
        else:
            bounds = [(SIZE*i//4,SIZE*(i+1)//4) for i in range(4)]
            with ThreadPoolExecutor(4) as pool:
                parts = list(pool.map(segment,bounds))
            with ARCHIVE.open("wb") as out:
                for path in parts:
                    out.write(path.read_bytes())
            archive = ARCHIVE
    else:
        archive = ARCHIVE
    if hashlib.md5(archive.read_bytes()).hexdigest()!=MD5:
        raise ValueError("Checksum mismatch")
    return archive


def extract(archive):
    import av
    stats = {}
    folder = ROOT/"primat"
    folder.mkdir(exist_ok=True)
    with tarfile.open(archive) as t:
        for name in sorted(t.getnames()):
            if not name.endswith("/seqinfo.ini"):
                continue
            prefix = name.rsplit("/",1)[0]
            clip = prefix.split("/")[-1]
            if not clip.startswith("vid_") or not clip[4:].isdigit():
                raise ValueError(clip)
            cfg = configparser.ConfigParser()
            cfg.read_string(t.extractfile(name).read().decode())
            meta = cfg["Sequence"]
            gt = defaultdict(list)
            for line in t.extractfile(prefix+"/gt/gt.txt").read().splitlines():
                n,_,x,y,w,h,active,cls,_ = map(float,line.split(b","))
                if active!=1 or cls!=1 or not(0<=x<x+w<=1920 and 0<=y<y+h<=1080):
                    raise ValueError((clip,line))
                gt[int(n)].append([(x+w/2)/1920,(y+h/2)/1080,w/1920,h/1080])
            payload = t.extractfile("macaque_videos_test/Videos/"+clip+".mp4").read()
            sampled = {}
            with av.open(io.BytesIO(payload)) as video:
                stream = video.streams.video[0]
                stream.thread_count = 3
                for n,frame in enumerate(video.decode(stream),1):
                    if (n-1)%15 or not gt[n]:
                        continue
                    if (frame.width,frame.height)!=(1920,1080):
                        raise ValueError("Resolution mismatch")
                    key = f"{clip}_{n:04}"
                    frame.to_image().save(folder/(key+".jpg"),quality=93)
                    sampled[key]=gt[n]
            if n!=int(meta["seqLength"]):
                raise ValueError((clip,n))
            stats[clip] = dict(frames=n, fps=int(meta["frameRate"]), sampled=sampled)
            print(clip,n,len(sampled),flush=True)
    if len(stats)!=12:
        raise ValueError("Unexpected number of sequences")
    (folder/"labels.json").write_text(json.dumps(stats))


if __name__=="__main__":
    extract(acquire())
