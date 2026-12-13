"""Cluster across sources and export one monkey detection class with negative images."""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_dataset import DATA, WORK, OUT, screen, scan

SPLITS = ["train", "valid", "test"]
PRIORITY = ["ZooD", "ZooC", "intruder", "small", "crop", "field", "legacy"]


def fields():
    for path in sorted((DATA / "agrifield").glob("*.jpg")):
        if int(path.stem) % 5:
            yield dict(source="field", key=path.name, status="texture_subsample")
            continue
        yield screen("field", path.name, path.read_bytes(), [], "agricultural")


def components(rows):
    # Compare both orientations to catch mirrored images even with ties in dHash.
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[root(j)] = root(i)

    seen = {}
    for i, r in enumerate(rows):
        key = (r["source"], r["key"].split("/")[-1].split(".rf.")[0])
        if key in seen:
            join(i, seen[key])
        seen[key] = i

    rotations = json.loads((WORK / "rotations.json").read_text())
    a = np.array([[r["normal"], r["mirror"]] for r in rows], dtype=np.uint64)
    for i, (left, right) in enumerate(a):
        for code in (left, right, *rotations.get(rows[i]["uid"], [])):
            for j in np.nonzero(np.bitwise_count(a[:i] ^ np.uint64(code)) <= 4)[0]:
                join(i, int(j))
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(root(i), []).append(row)
    return groups.values()


def select(rows):
    exclusions = set(Path("scripts/exclusions.txt").read_text().split())
    rows.sort(key=lambda r: PRIORITY.index(r["source"]))
    candidates = [r for r in rows if r["status"] == "eligible"]
    for group in components(candidates):
        best = min(group, key=lambda r: (PRIORITY.index(r["source"]), -r["contrast"], r["uid"]))
        conflict = len({bool(r["boxes"]) for r in group}) > 1
        for r in group:
            r["cluster"] = best["uid"]
            r["status"] = "conflicting_labels" if conflict else "duplicate"
        if any(r["uid"] in exclusions for r in group):
            for r in group:
                r["status"] = "review_exclusion"
            continue
        if conflict:
            continue
        best["status"] = "kept"
        source = best["source"]
        if source == "intruder":
            split = "test"
        elif source == "field" and best["light"] < 40:
            best["status"] = "underexposed"
            continue
        elif source == "ZooD" or (source == "small" and not best["boxes"]
                                 and int(best["uid"][-4:], 16) % 3 == 0):
            split = "valid"
        else:
            split = "train"
        best["split"] = split


def load():
    rows = []
    for tag in ("legacy", "kaggle", "kyoto", "field"):
        with (WORK / (tag + ".jsonl")).open(encoding="utf8") as f:
            rows.extend(json.loads(line) for line in f)
    if sum(r["source"] == "legacy" for r in rows) != 10949:
        raise ValueError("Incomplete legacy scan")
    if len([r for r in rows if r["source"] in {"ZooC", "ZooD"}]) != 1200:
        raise ValueError("Incomplete Kyoto scan")
    return rows


def stats(batch):
    positives = [r for r in batch if r["boxes"]]
    area = np.array([w*h for r in positives for x,y,w,h in r["boxes"]])
    return dict(images=len(batch), positives=len(positives), negatives=len(batch)-len(positives),
                boxes=len(area), multi=sum(len(r["boxes"]) > 1 for r in positives),
                tiny=int(sum(area < .0025)), small=int(sum(area < .01)),
                large=int(sum(area > .5)), median_area_pct=round(float(np.median(area))*100, 2) if len(area) else None,
                median_luma=round(float(np.median([r["light"] for r in batch])), 1) if batch else None)


def report(rows):
    keep = [r for r in rows if r["status"] == "kept"]
    info = {"total": stats(keep), "splits": {}, "sources": {}, "decisions": {}}
    for split in SPLITS:
        info["splits"][split] = stats([r for r in keep if r["split"] == split])
    for source in PRIORITY:
        info["sources"][source] = stats([r for r in keep if r["source"] == source])
        info["decisions"][source] = dict(Counter(r["status"] for r in rows if r["source"] == source))
    info["crop_labels"] = dict(Counter(r["label"] for r in keep if r["source"] == "crop"))
    print(json.dumps(info, indent=2), flush=True)
    return info


def export(rows, info):
    if OUT.exists():
        raise FileExistsError("Use a fresh destination or archive your previous unified folder")
    for split in SPLITS:
        for kind in ("images", "labels"):
            (OUT / split / kind).mkdir(parents=True)
    def emit(r):
        dest = OUT / r["split"]
        uid = r["uid"]
        shutil.copyfile(WORK / (uid+".jpg"), dest / "images" / (uid+".jpg"))
        text = "".join("0 " + " ".join(f"{v:.9f}" for v in box) + "\n" for box in r["boxes"])
        (dest / "labels" / (uid+".txt")).write_text(text)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(emit, [r for r in rows if r["status"] == "kept"]))
    with (OUT / "manifest.jsonl").open("w", encoding="utf8") as f:
        for r in rows:
            print(json.dumps(r), file=f)
    (OUT / "data.yaml").write_text("train: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['monkey']\n")
    (OUT / "eda.json").write_text(json.dumps(info, indent=2)+"\n")


def verify():
    with (OUT / "manifest.jsonl").open(encoding="utf8") as f:
        kept = [r for r in map(json.loads, f) if r["status"] == "kept"]
    assert len(kept) == len({r["cluster"] for r in kept}) == len({r["sha256"] for r in kept})
    assert len(components(kept)) == len(kept)
    for split in SPLITS:
        folder = OUT / split
        names = {r["uid"] for r in kept if r["split"] == split}
        assert names == {p.stem for p in (folder / "images").glob("*.jpg")}
        assert names == {p.stem for p in (folder / "labels").glob("*.txt")}
    def check(r):
        folder = OUT / r["split"]
        with Image.open(folder / "images" / (r["uid"]+".jpg")) as img:
            img.load()
        lines = (folder / "labels" / (r["uid"]+".txt")).read_text().splitlines()
        assert len(lines) == len(r["boxes"])
        for line, box in zip(lines, r["boxes"]):
            cls, x, y, w, h = map(float, line.split())
            assert cls == 0 and w > 0 and h > 0
            assert w/2-1e-6 <= x <= 1-w/2+1e-6 and h/2-1e-6 <= y <= 1-h/2+1e-6
            assert np.allclose([x,y,w,h], box, atol=1e-9, rtol=0)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(check, kept))
    print(f"Verified {len(kept)} image/label pairs and cluster isolation")


if __name__ == "__main__":
    import sys
    if "verify" in sys.argv:
        verify()
    else:
        scan("field", fields())
        records = load()
        select(records)
        results = report(records)
        if "export" in sys.argv:
            export(records, results)
