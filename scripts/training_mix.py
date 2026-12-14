"""Select the release 6 training view while retaining the full image inventory."""
from collections import Counter
import hashlib
import json
from pathlib import Path

CONFIG = "train: train.txt\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['monkey']\n"


def category(row):
    """Estimate difficulty from scene tags, without claiming measured false alarms."""
    if row["boxes"]:
        return "monkey"
    source = row["source"]
    if source in {"field", "crop"}:
        return "easy"
    if source in {"WCS", "small"}:
        return "hard"
    if source == "openimages":
        tags = set(row["context"].removeprefix("distractor_").split("+"))
        return "easy" if tags <= {"house", "porch", "building"} else "hard"
    raise ValueError("Unclassified background source " + source)


def sample(rows):
    pools = {"monkey": [], "hard": [], "easy": []}
    seen = set()
    for row in rows:
        uid = row["uid"]
        if (row["split"] != "train" or "nc" in row["license"].lower()
                or uid in seen or Path(uid).name != uid):
            raise ValueError("Invalid training record " + uid)
        seen.add(uid)
        pools[category(row)].append(row)
    n = len(pools["monkey"])
    if not n:
        raise ValueError("No monkey images")
    # Round the background total first, then allocate three quarters to distractors.
    background = (n + 2) // 4
    hard = (3 * background + 2) // 4
    quotas = {"monkey": n, "hard": hard, "easy": background - hard}

    def order(row):
        return hashlib.sha256(row["uid"].encode()).digest()

    selected = []
    for key, count in quotas.items():
        if len(pools[key]) < count:
            raise ValueError(f"Need {count} {key} images, have {len(pools[key])}")
        selected.extend(sorted(pools[key], key=order)[:count])
    return sorted(selected, key=order)


def training_text(rows):
    selected = sample(r for r in rows if r["split"] == "train")
    return "".join(f"./train/images/{r['uid']}.jpg\n" for r in selected)


def install(root, rows):
    text = training_text(rows)
    (root / "train.txt").write_text(text, encoding="utf8")
    (root / "data.yaml").write_text(CONFIG, encoding="utf8")


if __name__ == "__main__":
    root = Path("data/unified")
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    if not any(r.get("release") == 6 for r in rows):
        raise ValueError("Release 6 required")
    install(root, rows)
    print(Counter(category(r) for r in sample(r for r in rows if r["split"] == "train")))
