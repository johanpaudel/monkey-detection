"""Configure and launch YOLO monkey detection training."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from verify_dataset import background_category, sample_80_15_5


def load_simple_yaml(path: Path) -> dict:
    """Parse flat key: value YAML hyperparameter settings."""
    data = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = [p.strip() for p in line.split(":", 1)]
        if val.lower() in {"true", "false"}:
            data[key] = val.lower() == "true"
        else:
            try:
                data[key] = int(val) if "." not in val else float(val)
            except ValueError:
                data[key] = val
    return data


def apply_ir_lowlight_augment(
    rgb: np.ndarray,
    rng: np.random.Generator,
    *,
    p_ir: float = 0.18,
    p_dark: float = 0.22,
) -> np.ndarray:
    """Apply optional monochrome IR conversion and gamma darkening to RGB arrays."""
    out = rgb.astype(np.float32) / 255.0
    if rng.random() < p_dark:
        gamma = float(rng.uniform(1.6, 2.6))
        out = np.power(np.clip(out, 0.0, 1.0), gamma)
    if rng.random() < p_ir:
        luma = 0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]
        out = np.stack([luma, luma, luma], axis=-1)
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def prepare_training_data(
    dataset_dir: Path,
    work_dir: Path,
    *,
    exclude_legacy: bool = False,
    exclude_noncommercial: bool = False,
) -> tuple[Path, dict]:
    """Return data.yaml for standard training, or generate a balanced filtered view."""
    manifest_path = dataset_dir / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]

    if exclude_legacy or exclude_noncommercial:
        filtered = [
            r
            for r in train_rows
            if not (exclude_legacy and r["source"] == "legacy")
            and not (exclude_noncommercial and "nc" in r["license"].lower())
        ]
        if not filtered:
            raise ValueError("No eligible training rows remaining after filtering")
        selected = sample_80_15_5(filtered)
        work_dir.mkdir(parents=True, exist_ok=True)
        train_txt = work_dir / "train_filtered.txt"
        train_txt.write_text(
            "\n".join((dataset_dir / "train" / "images" / f"{r['uid']}.jpg").resolve().as_posix() for r in selected) + "\n",
            encoding="utf-8",
        )
        yaml_path = work_dir / "filtered_data.yaml"
        yaml_path.write_text(
            f"train: {train_txt.resolve().as_posix()}\n"
            f"val: {(dataset_dir / 'valid' / 'images').resolve().as_posix()}\n"
            f"test: {(dataset_dir / 'test' / 'images').resolve().as_posix()}\n"
            "nc: 1\n"
            "names: ['monkey']\n",
            encoding="utf-8",
        )
    else:
        selected = train_rows
        yaml_path = dataset_dir / "data.yaml"

    square_n = sum(1 for r in selected if 0.98 <= (r["width"] / max(1, r["height"])) <= 1.02)
    stats = {
        "train_images": len(selected),
        "monkey_images": sum(bool(r.get("boxes")) for r in selected),
        "hard_negatives": sum(background_category(r) == "hard" for r in selected),
        "easy_negatives": sum(background_category(r) == "easy" for r in selected),
        "noncommercial_images": sum("nc" in r["license"].lower() for r in selected),
        "square_images": square_n,
        "square_pct": round(100.0 * square_n / max(1, len(selected)), 2),
        "exclude_legacy": exclude_legacy,
        "exclude_noncommercial": exclude_noncommercial,
        "yaml_path": str(yaml_path),
    }
    return yaml_path, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--model", default="yolo11s.pt", help="Base checkpoint for fine-tuning")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size (e.g. 960 or 1280)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--exclude-legacy", action="store_true", help="Exclude 1:1 squashed legacy images")
    parser.add_argument("--exclude-noncommercial", action="store_true", help="Exclude CC BY-NC images")
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/train_config"))
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration without running training")
    args = parser.parse_args(argv)

    cfg = load_simple_yaml(args.config)
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    yaml_path, stats = prepare_training_data(
        args.dataset,
        args.work_dir,
        exclude_legacy=args.exclude_legacy,
        exclude_noncommercial=args.exclude_noncommercial,
    )
    print(json.dumps({"hyperparams": cfg, "data": stats, "model": args.model}, indent=2))
    if args.dry_run:
        return 0

    from ultralytics import YOLO

    yolo = YOLO(args.model)
    train_kwargs = {k: v for k, v in cfg.items() if k != "task"}
    yolo.train(data=str(yaml_path), **train_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
