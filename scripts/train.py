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


def build_cctv_augmentations(scale: float = 1.0) -> list:
    """Build pixel-only Albumentations transforms simulating Pokhara CCTV/IR conditions."""
    if scale <= 0.0:
        return []
    try:
        import albumentations as A
    except ImportError:
        return []

    def p(prob: float) -> float:
        return min(1.0, max(0.0, prob * scale))

    try:
        compression = A.ImageCompression(quality_range=(32, 80), p=p(0.25))
    except TypeError:
        compression = A.ImageCompression(quality_lower=32, quality_upper=80, p=p(0.25))

    try:
        noise = A.GaussNoise(std_range=(0.01, 0.04), p=p(0.12))
    except TypeError:
        noise = A.GaussNoise(var_limit=(10.0, 45.0), p=p(0.12))

    return [
        A.ToGray(p=p(0.15)),
        A.RandomGamma(gamma_limit=(65, 165), p=p(0.25)),
        A.RandomBrightnessContrast(brightness_limit=0.22, contrast_limit=0.22, p=p(0.25)),
        compression,
        A.OneOf(
            [
                A.MotionBlur(blur_limit=(3, 7), p=1.0),
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            ],
            p=p(0.15),
        ),
        noise,
    ]


def parse_cache_arg(val: str | None):
    """Convert CLI --cache strings into Ultralytics cache values."""
    if val is None:
        return None
    low = val.strip().lower()
    if low == "false":
        return False
    if low == "true":
        return True
    if low in {"ram", "disk"}:
        return low
    raise ValueError(f"Unsupported --cache value: {val}")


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
    parser.add_argument("--model", default="yolo11m.pt", help="Base checkpoint for fine-tuning")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size (e.g. 960 or 1280)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--project", default=None, help="Training runs output directory")
    parser.add_argument("--name", default=None, help="Run name")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader worker count")
    parser.add_argument("--cache", default=None, help="Dataset cache mode: false, true, ram, or disk")
    parser.add_argument("--cctv-aug-scale", type=float, default=1.0, help="Probability scale for CCTV augmentations (0 disables)")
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
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.project is not None:
        cfg["project"] = args.project
    if args.name is not None:
        cfg["name"] = args.name
    if args.workers is not None:
        cfg["workers"] = args.workers
    cache_val = parse_cache_arg(args.cache)
    if cache_val is not None:
        cfg["cache"] = cache_val

    cctv_augs = build_cctv_augmentations(args.cctv_aug_scale)
    yaml_path, stats = prepare_training_data(
        args.dataset,
        args.work_dir,
        exclude_legacy=args.exclude_legacy,
        exclude_noncommercial=args.exclude_noncommercial,
    )
    print(json.dumps({"hyperparams": cfg, "data": stats, "model": args.model, "cctv_aug_count": len(cctv_augs)}, indent=2))
    if args.dry_run:
        return 0

    from ultralytics import YOLO

    yolo = YOLO(args.model)
    train_kwargs = {k: v for k, v in cfg.items() if k != "task"}
    if cctv_augs:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "augmentations" in DEFAULT_CFG_DICT:
            train_kwargs["augmentations"] = cctv_augs
        else:
            import albumentations as A
            from ultralytics.models.yolo.detect import DetectionTrainer

            class CctvDetectionTrainer(DetectionTrainer):
                def build_dataset(self, img_path, mode="train", batch=None):
                    ds = super().build_dataset(img_path, mode=mode, batch=batch)
                    if mode == "train":
                        for tr in getattr(ds.transforms, "transforms", []):
                            if hasattr(tr, "transform") and tr.transform is not None:
                                prev = tr.transform
                                bbox_proc = getattr(prev, "processors", {}).get("bboxes")
                                tr.transform = A.Compose(
                                    list(getattr(prev, "transforms", [prev])) + cctv_augs,
                                    bbox_params=bbox_proc.params if bbox_proc is not None else None,
                                )
                    return ds

            train_kwargs["trainer"] = CctvDetectionTrainer

    yolo.train(data=str(yaml_path), **train_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
