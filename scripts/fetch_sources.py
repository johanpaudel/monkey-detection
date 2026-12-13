"""Download public archives or CRC-checked ZIP subsets to ignored local storage."""
import argparse
import io
import json
import struct
import time
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

DATA = Path("data/raw")
KYOTO = "https://www.pri.kyoto-u.ac.jp/datasets/macaquepose/macaquepose_v1.zip"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
INTRUDER = KAGGLE + "tarunbisht11/intruder-detection"


def get(url, path, span=None):
    if path.exists() and path.stat().st_size:
        return
    headers = {"Range": "bytes=" + span} if span else {}
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=50) as r:
                if span and r.status != 206:
                    raise ValueError("Range requests unavailable")
                payload = r.read()
            path.write_bytes(payload)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def index(name):
    # Rebase the ZIP64 directory pointers to the downloaded suffix only.
    b = bytearray((DATA / (name + ".end")).read_bytes())
    pos = b.rfind(b"PK\x06\x07")
    if pos < 56 or b[pos-56:pos-52] != b"PK\x06\x06":
        raise ValueError("Expected the source ZIP64 footer")
    struct.pack_into("<Q", b, pos+8, pos-56)
    struct.pack_into("<Q", b, pos-8, pos-56-struct.unpack_from("<Q", b, pos-16)[0])
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        return z.infolist()


def member(info, raw, offset=0):
    if raw[offset:offset+4] != b"PK\x03\x04":
        raise ValueError(info.filename)
    n, m = struct.unpack_from("<HH", raw, offset+26)
    start = offset+30+n+m
    data = raw[start:start+info.compress_size]
    if info.compress_type == 8:
        import zlib
        data = zlib.decompress(data, -15)
    if len(data) != info.file_size or zipfile.crc32(data) != info.CRC:
        raise ValueError("CRC mismatch " + info.filename)
    return data


def kyoto(count):
    get(KYOTO, DATA / "kyoto.end", "-5000000")
    get(KYOTO, DATA / "kyoto.start", "0-6077354")
    files = index("kyoto")
    folder = DATA / "kyoto"
    folder.mkdir(exist_ok=True)
    for f in files[1:3]:
        (folder / Path(f.filename).name).write_bytes(
            member(f, (DATA / "kyoto.start").read_bytes(), f.header_offset))
    chosen = []
    for zoo in ("ZooC", "ZooD"):
        group = [f for f in files if f.filename.startswith("v1/images/" + zoo + "_")]
        chosen.append(sorted(group, key=lambda f: (f.compress_size, f.filename))[:count])

    def download(f):
        dest = folder / Path(f.filename).name
        if dest.exists() and zipfile.crc32(dest.read_bytes()) == f.CRC:
            return
        part = dest.with_suffix(".part")
        try:
            get(KYOTO, part, f"{f.header_offset}-{f.header_offset+f.compress_size+255}")
            dest.write_bytes(member(f, part.read_bytes()))
        except (OSError, ValueError) as e:
            print(f.filename, str(e)[:90], flush=True)
        finally:
            part.unlink(missing_ok=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(download, [f for pair in zip(*chosen) for f in pair]))
    print("Kyoto images", len(list(folder.glob("*.jpg"))), flush=True)


def fields():
    root = DATA / "agrifield"
    root.mkdir(exist_ok=True)
    url = ("https://datasets-server.huggingface.co/rows?dataset=dtu-pcas%2FAgriField-40K"
           "&config=default&split=train&length=100&offset=")
    for offset in (0, 8000, 16000, 24000):
        with urlopen(url+str(offset), timeout=60) as r:
            rows = json.load(r)["rows"]

        def fetch(row):
            src = row["row"]["image"]["src"]
            if not src.startswith("https://datasets-server.huggingface.co/cached-assets/dtu-pcas/AgriField-40K/"):
                raise ValueError("Unexpected asset host")
            get(src, root / f'{int(row["row_idx"]):05}.jpg')

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, rows))
        print(offset, "complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["kyoto", "kaggle", "intruder", "fields"])
    parser.add_argument("--per-zoo", type=int, default=600)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True, parents=True)
    if args.source == "kyoto":
        kyoto(args.per_zoo)
    elif args.source == "fields":
        fields()
    elif args.source == "kaggle":
        for name, ref in [("crops", "aman2000jaiswal/agriculture-crop-images"),
                          ("small", "tarunbisht11/yolo-animal-detection-small")]:
            get(KAGGLE + ref, DATA / (name + ".zip"))
    else:
        get(INTRUDER, DATA / "intruder.end", "-5000000")
        get(INTRUDER, DATA / "intruder.test", "4522395079-4522481753")
        get(INTRUDER, DATA / "intruder.prefix", "0-349999999")


if __name__ == "__main__":
    main()
