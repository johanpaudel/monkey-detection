"""Extra orientation fingerprints for the pre-rotated legacy photos."""
import json
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
from prepare_dataset import WORK, dhash, RESIZE


def rotated(uid):
    with Image.open(WORK / (uid+".jpg")) as im:
        im.draft("L", (160, 160))
        im = im.convert("L").resize((96,96), RESIZE)
    return uid, [dhash(v) for t in (90,180,270)
                 for v in (im.rotate(t), ImageOps.mirror(im.rotate(t)))]


if __name__ == "__main__":
    with (WORK/"legacy.jsonl").open() as f:
        names = [r["uid"] for r in map(json.loads, f) if r["status"] == "eligible"]
    with ThreadPoolExecutor(6) as pool:
        hashes = dict(pool.map(rotated, names))
    (WORK/"rotations.json").write_text(json.dumps(hashes))
    print(len(hashes), "rotation checks")
