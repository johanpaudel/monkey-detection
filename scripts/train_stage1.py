"""Configure and launch Stage-1 training without exposing NC research data."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import training_mix


def load_simple_yaml(path: Path) -> dict:
    data = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = [p.strip() for p in line.split(":", 1)]
        if v.lower() in {"true", "false"}:
            data[k] = v.lower() == "true"
        else:
            try:
                data[k] = int(v) if "." not in v else float(v)
            except ValueError:
                data[k] = v
    return data


def apply_ir_lowlight_augment(
    rgb: np.ndarray,
    rng: np.random.Generator,
    *,
    p_ir: float = 0.18,
    p_dark: float = 0.22,
) -> np.ndarray:
    """Convert RGB positives to 3-channel IR-grayscale and/or darker gamma."""
    out = rgb.astype(np.float32) / 255.0
    if rng.random() < p_dark:
        gamma = float(rng.uniform(1.6, 2.6))
        out = np.power(np.clip(out, 0.0, 1.0), gamma)
    if rng.random() < p_ir:
        luma = 0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]
        out = np.stack([luma, luma, luma], axis=-1)
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def balance_filtered_training(rows: list[dict], *, inventory=False) -> list[dict]:
    """Preserve the release 5 sampling target in the optional no-legacy view."""
    def order(r):
        return hashlib.sha256(r["uid"].encode()).digest()

    positives = [r for r in rows if r["boxes"]]
    negatives = [r for r in rows if not r["boxes"]]
    if not positives or not negatives:
        raise ValueError("Training requires both monkey images and backgrounds")
    # Cap only the newly added, nonlocal, tagged examples. All images remain
    # available in the unified dataset. Unknown species stay unknown.
    n = sum(r.get("species") == "Macaca assamensis" for r in positives)
    omit = set()
    if n:
        for prefix, target in (("Macaca mulatta", round(23*n/6)),
                               ("Semnopithecus ", round(2*n/6))):
            group = [r for r in positives if r.get("species","").startswith(prefix)]
            removable = [r for r in group if r.get("release")==6 and r.get("region")=="Regional"]
            removable.sort(key=lambda r:(len(r["boxes"])>1, -min(b[2]*b[3] for b in r["boxes"]), order(r)))
            omit.update(r["uid"] for r in removable[:max(0,len(group)-target)])
    positives = [r for r in positives if r["uid"] not in omit]
    if inventory:
        return positives + negatives
    # Historical release 6 comparison used by the original EDA.
    n = min(len(negatives),len(positives))
    return sorted(positives,key=order)[:n] + sorted(negatives,key=order)[:n]


def write_filtered_dataset_yaml(
    unified_dir: Path,
    out_dir: Path,
    *,
    exclude_sources: tuple[str, ...] = ("legacy",),
) -> tuple[Path, dict]:
    """Generate a training list excluding squashed legacy frames and any NC records."""
    rows = [json.loads(line) for line in (unified_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    excluded = set(exclude_sources)
    train_rows = [
        r for r in rows
        if r["split"] == "train" and r["source"] not in excluded and "nc" not in r["license"].lower()
    ]
    if not train_rows:
        raise ValueError("No eligible training rows remaining after filtering")
    sampled = any(r.get("release") == 6 for r in train_rows)
    balanced = "legacy" in excluded and sampled
    if balanced:
        train_rows = balance_filtered_training(train_rows, inventory=True)
    if sampled:
        train_rows = training_mix.sample(train_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_txt = out_dir / "train_filtered.txt"
    paths = [
        (unified_dir / "train/images" / f"{r['uid']}.jpg").resolve().as_posix()
        for r in train_rows
    ]
    if any("/research/" in p.lower() for p in paths):
        raise ValueError("Research path leaked into training list")
    train_txt.write_text("\n".join(paths) + "\n", encoding="utf-8")

    yaml_path = out_dir / "stage1_data.yaml"
    val_dir = (unified_dir / "valid/images").resolve().as_posix()
    test_dir = (unified_dir / "test/images").resolve().as_posix()
    yaml_path.write_text(
        f"train: {train_txt.resolve().as_posix()}\n"
        f"val: {val_dir}\n"
        f"test: {test_dir}\n"
        "nc: 1\n"
        "names: ['monkey']\n",
        encoding="utf-8",
    )
    square_n = sum(1 for r in train_rows if 0.98 <= (r["width"] / max(1, r["height"])) <= 1.02)
    stats = {
        "train_images": len(train_rows),
        "monkey_images": sum(bool(r.get("boxes")) for r in train_rows),
        "background_images": sum(not r.get("boxes") for r in train_rows),
        "balanced_no_legacy": balanced,
        "excluded_sources": sorted(excluded),
        "square_images": square_n,
        "square_pct": round(100.0 * square_n / len(train_rows), 2),
        "yaml_path": str(yaml_path),
    }
    if sampled:
        stats["hard_negatives"] = sum(training_mix.category(r) == "hard" for r in train_rows)
        stats["easy_negatives"] = sum(training_mix.category(r) == "easy" for r in train_rows)
    return yaml_path, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/unified"))
    parser.add_argument("--config", type=Path, default=Path("configs/pokhara_stage1.yaml"))
    parser.add_argument("--model", default="yolo11s.pt", help="Base checkpoint for Stage-1 fine-tuning")
    parser.add_argument("--imgsz", type=int, default=None, help="Override imgsz (e.g. 960 or 1280)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--exclude-legacy", action="store_true", help="Exclude 1:1 squashed legacy images")
    parser.add_argument("--work-dir", type=Path, default=Path("data/cache/stage1"))
    parser.add_argument("--dry-run", action="store_true", help="Prepare and validate config without training")
    args = parser.parse_args(argv)

    cfg = load_simple_yaml(args.config)
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    exclude = ("legacy",) if args.exclude_legacy else ()
    yaml_path, stats = write_filtered_dataset_yaml(args.dataset, args.work_dir, exclude_sources=exclude)
    summary = {"hyperparams": cfg, "data": stats, "model": args.model}
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0

    from ultralytics import YOLO

    yolo = YOLO(args.model)
    train_kwargs = {k: v for k, v in cfg.items() if k != "task"}
    yolo.train(data=str(yaml_path), **train_kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
