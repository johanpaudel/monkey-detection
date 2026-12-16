"""Verify dataset integrity, perceptual deduplication, 80:15:5 balance, and split isolation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SPLITS = ("train", "valid", "test")
EXPECTED_DATA_YAML = "train: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['monkey']\n"
RESIZE = Image.Resampling.LANCZOS


def dhash(im: Image.Image) -> int:
    """Compute a 64-bit difference hash for perceptual near-duplicate matching."""
    arr = np.asarray(im.resize((9, 8), RESIZE))
    return int.from_bytes(np.packbits(arr[:, 1:] > arr[:, :-1]).tobytes(), "big")


def fingerprint(path: Path) -> dict:
    """Compute SHA-256, image dimensions, and normal/mirrored 64-bit dHash."""
    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as img:
        img.load()
        if img.getexif().get(274, 1) != 1:
            raise ValueError(f"Unexpected EXIF orientation in {path}")
        mono = img.convert("L").resize((96, 96), RESIZE)
        return {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "width": img.width,
            "height": img.height,
            "normal": dhash(mono),
            "mirror": dhash(ImageOps.mirror(mono)),
        }


def background_category(row: dict) -> str:
    """Classify a record into monkey, hard negative, or easy negative."""
    if row["boxes"]:
        return "monkey"
    ctx = row.get("context", "")
    if ctx.startswith("easy_"):
        return "easy"
    if ctx.startswith("hard_"):
        return "hard"
    source = row["source"]
    if source in {"field", "crop"}:
        return "easy"
    if source in {"WCS", "SWG", "small", "intruder"}:
        return "hard"
    if source == "openimages":
        tags = set(ctx.removeprefix("distractor_").split("+"))
        return "easy" if tags <= {"house", "porch", "building"} else "hard"
    raise ValueError(f"Unclassified background source: {source}")


def target_quotas(monkey_count: int) -> dict[str, int]:
    """Compute exact 80:15:5 target counts from monkey positive image count."""
    if monkey_count < 1:
        raise ValueError("Training split must contain at least one monkey image")
    background = (monkey_count + 2) // 4
    hard = (3 * background + 2) // 4
    return {"monkey": monkey_count, "hard": hard, "easy": background - hard}


def sample_80_15_5(rows: list[dict]) -> list[dict]:
    """Deterministically sample records to satisfy the 80:15:5 positive/background mix."""
    pools: dict[str, list[dict]] = {"monkey": [], "hard": [], "easy": []}
    seen = set()
    for row in rows:
        uid = row["uid"]
        if uid in seen or Path(uid).name != uid:
            raise ValueError(f"Invalid or duplicate record uid: {uid}")
        seen.add(uid)
        pools[background_category(row)].append(row)

    quotas = target_quotas(len(pools["monkey"]))

    def order(row: dict) -> bytes:
        return hashlib.sha256(row["uid"].encode()).digest()

    selected = []
    for key, count in quotas.items():
        if len(pools[key]) < count:
            raise ValueError(f"Need {count} {key} images, found {len(pools[key])}")
        selected.extend(sorted(pools[key], key=order)[:count])
    return sorted(selected, key=order)


def box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two normalized YOLO [cx, cy, w, h] boxes."""
    ix = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    iy = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0.0 else 0.0


def validate_boxes(boxes: list[list[float]]) -> list[list[float]]:
    """Validate normalized YOLO box geometry within [0, 1]."""
    for x, y, w, h in boxes:
        if not (
            0 < w <= 1
            and 0 < h <= 1
            and w / 2 - 1e-7 <= x <= 1 - w / 2 + 1e-7
            and h / 2 - 1e-7 <= y <= 1 - h / 2 + 1e-7
        ):
            raise ValueError(f"Invalid YOLO box geometry {(x, y, w, h)}")
    return boxes


def read_yolo_labels(path: Path) -> list[list[float]]:
    """Read and validate single-class YOLO bounding boxes from a label file."""
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, *coords = line.split()
        if cls != "0":
            raise ValueError(f"Expected class id 0 in {path}, got {cls}")
        boxes.append([float(v) for v in coords])
    return validate_boxes(boxes)


def find_duplicates(rows: list[dict]) -> list[dict]:
    """Detect exact byte duplicates and perceptual dHash matches (Hamming distance <= 4)."""
    hashes = np.empty((len(rows), 2), dtype=np.uint64)
    digests: dict[str, str] = {}
    kept_uids: list[str] = []
    duplicates = []
    for row in rows:
        n = len(kept_uids)
        match = digests.get(row["sha256"])
        for h in (row["normal"], row["mirror"]):
            if match:
                break
            hits = np.flatnonzero(np.bitwise_count(hashes[:n] ^ np.uint64(h)) <= 4)
            if len(hits):
                match = kept_uids[int(hits[0]) // 2]
        if match:
            duplicates.append({"uid": row["uid"], "match": match, "split": row["split"]})
            continue
        hashes[n] = row["normal"], row["mirror"]
        digests[row["sha256"]] = row["uid"]
        kept_uids.append(row["uid"])
    return duplicates


def validate_manifest(rows: list[dict], *, check_train_ratio: bool = True) -> None:
    """Validate split isolation, holdout cleanliness, box geometry, and training balance."""
    groups: dict[tuple[str, str], str] = {}
    uids = set()
    train_rows = []
    for r in rows:
        uid, split = r["uid"], r["split"]
        if uid in uids or split not in SPLITS or Path(uid).name != uid:
            raise ValueError(f"Invalid record metadata for {uid} ({split})")
        uids.add(uid)
        for field in ("group", "sequence", "contributor", "site"):
            val = r.get(field)
            if val and groups.setdefault((field, str(val)), split) != split:
                raise ValueError(f"Split leakage: {field}={val} appears in multiple splits")
        if r.get("annotation") == "draft":
            raise ValueError(f"Draft annotation not permitted in {split}: {uid}")
        if r.get("source") == "legacy":
            raise ValueError(f"Legacy squashed image not permitted in {split}: {uid}")
        if split in ("valid", "test"):
            if "nc" in r["license"].lower():
                raise ValueError(f"Noncommercial image not permitted in holdout {split}: {uid}")
        boxes = validate_boxes(r["boxes"])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if box_iou(boxes[i], boxes[j]) > 0.85:
                    raise ValueError(f"Duplicate overlapping boxes in {uid}")
        if split == "train":
            train_rows.append(r)

    if check_train_ratio:
        counts = Counter(background_category(r) for r in train_rows)
        quotas = target_quotas(counts["monkey"])
        actual = {k: counts.get(k, 0) for k in ("monkey", "hard", "easy")}
        if actual != quotas:
            raise ValueError(f"Training mix {actual} does not match expected 80:15:5 quotas {quotas}")


def verify_dataset(dataset_dir: Path, *, workers: int = 6) -> dict:
    """Verify data.yaml, manifest invariants, duplicate-free hashes, and all image/label files."""
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists() or yaml_path.read_text(encoding="utf-8") != EXPECTED_DATA_YAML:
        raise ValueError(f"Invalid or missing data.yaml in {dataset_dir}")

    manifest_path = dataset_dir / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("manifest.jsonl is empty")

    validate_manifest(rows)
    duplicates = find_duplicates(rows)
    if duplicates:
        raise ValueError(f"Found {len(duplicates)} duplicate images in manifest (first: {duplicates[0]})")

    for split in SPLITS:
        names = {r["uid"] for r in rows if r["split"] == split}
        if not names:
            raise ValueError(f"No records found for split {split}")
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            sub_dir = dataset_dir / split / sub
            if not sub_dir.is_dir():
                raise ValueError(f"Missing split directory {sub_dir}")
            expected = {f"{uid}{ext}" for uid in names}
            actual = {p.name for p in sub_dir.iterdir()}
            if actual != expected:
                raise ValueError(f"File mismatch in {sub_dir}: missing={len(expected - actual)}, extra={len(actual - expected)}")

    def check_pair(r: dict) -> None:
        split_dir = dataset_dir / r["split"]
        uid = r["uid"]
        found = fingerprint(split_dir / "images" / f"{uid}.jpg")
        for key, val in found.items():
            if r[key] != val:
                raise ValueError(f"Image metadata mismatch for {uid} ({key})")
        actual_boxes = read_yolo_labels(split_dir / "labels" / f"{uid}.txt")
        if len(actual_boxes) != len(r["boxes"]) or any(
            abs(a - b) > 1e-6 for ab, rb in zip(actual_boxes, r["boxes"]) for a, b in zip(ab, rb)
        ):
            raise ValueError(f"Label mismatch for {uid}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(check_pair, rows))

    split_counts = Counter(r["split"] for r in rows)
    train_cats = Counter(background_category(r) for r in rows if r["split"] == "train")
    print(
        f"Verified {len(rows)} image-label pairs across "
        f"train ({split_counts['train']}), valid ({split_counts['valid']}), test ({split_counts['test']}) "
        f"at {dataset_dir}"
    )
    return {
        "total": len(rows),
        "splits": dict(split_counts),
        "train_mix": {k: train_cats.get(k, 0) for k in ("monkey", "hard", "easy")},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data"), help="Dataset root containing train/valid/test")
    args = parser.parse_args(argv)
    verify_dataset(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
