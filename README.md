# Monkey Detection

Single-class (`0: monkey`) YOLO object detection pipeline and local camera inference CLI built for Pokhara Metropolitan City crop-raiding and urban monkey monitoring.

## Dataset Summary

The local dataset is organized in a standard three-split YOLO layout (`data/train`, `data/valid`, `data/test`) with **6,923** verified image-label pairs and **7,170** bounding boxes. Squashed legacy frames (`source=legacy`) have been purged and replaced with curated urban, rooftop, utility-wire, and Pokhara-proxy distractor imagery. See [docs/dataset.md](docs/dataset.md) and [data/README.md](data/README.md) for species coverage, licensing terms, and verification guarantees.

| Split | Images | Monkey Positives | Negatives | Bounding Boxes | Notes |
|---|---:|---:|---:|---:|---|
| `train` | 5,006 | 4,005 (80%) | 1,001 (15% hard / 5% easy) | 6,372 | Urban/CCTV-proxy & regional wildlife; zero drafts, zero legacy |
| `valid` | 553 | 267 | 286 | 477 | Contributor, group, sequence, and site-isolated; zero drafts |
| `test` | 1,364 | 233 | 1,131 | 321 | Held-out evaluation including static camera-trap & intruder scenes |
| **Total** | **6,923** | **4,505** | **2,418** | **7,170** | Verified deduplicated (`dHash` >= 5 & `SHA-256`) and split-isolated |

## Installation

Python 3.10+ is required. Create a virtual environment and install the package:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

To run dataset verification and EDA checks (`numpy` and `Pillow`):

```powershell
python -m pip install -e ".[dataset]"
```

## Training, EDA & Evaluation

1. Verify dataset integrity, labels, hashes, `80:15:5` stratification, and split isolation:
   ```powershell
   python scripts/verify_dataset.py
   ```
2. Generate pre-training EDA metrics and diagnostic charts:
   ```powershell
   python scripts/eda.py --output outputs/eda_summary.json --charts-dir outputs/eda_charts
   ```
3. Launch YOLO training using [configs/train.yaml](configs/train.yaml):
   ```powershell
   python scripts/train.py --model yolo11m.pt
   ```
   Pass `--exclude-noncommercial` to exclude `CC BY-NC` / `CC BY-NC-SA` training images while preserving the `80:15:5` ratio, or `--dry-run` to inspect hyperparameters and split counts without training.
4. Evaluate trained weights by species, pixel scale (`<32 px`, `32-63 px`, `>=64 px`), spatial zone, lighting/IR, and background source:
   ```powershell
   python scripts/evaluate.py --model models/best.pt --output outputs/evaluation.json
   ```

## Local Inference CLI

Place trained weights in `models/best.pt` (kept out of Git), then run inference on stills, video files, webcams, or authorized RTSP streams:

```powershell
python -m monkey_detector --model models/best.pt --source sample.jpg --output outputs
python -m monkey_detector --model models/best.pt --source sample.mp4 --output outputs
python -m monkey_detector --model models/best.pt --source 0 --output outputs
```

For live RTSP feeds on a VPS, pass camera/webhook URLs via environment variables and use `--save-mode alerts` so disk usage stays bounded while tracking instantaneous (`monkey_count`), smoothed (`smoothed_count`), and deduplicated troop (`event_unique_count` / `session_unique_count`) monkey counts:

```powershell
$env:CAMERA_URL = "rtsp://user:password@camera-address/stream"
python -m monkey_detector --model models/best.pt --source-env CAMERA_URL --camera-id ward-16-cam1 `
  --imgsz 1280 --confidence 0.65 --save-mode alerts --min-hits 3 --window 5 --cooldown-seconds 30 `
  --roi "0.0,0.4;1.0,0.4;1.0,1.0;0.0,1.0" --output outputs/ward-16-cam1
```

Each run writes `detections.jsonl`, `summary.json`, and alert snapshots in `alerts/`. See [deploy/monkey-detector.service](deploy/monkey-detector.service) for Ubuntu `systemd` setup.

## Repository Layout

- `src/monkey_detector/` — inference CLI, multi-object troop counter/tracker, threaded RTSP capture, polygon ROI filtering, and temporal alert debouncing
- `deploy/monkey-detector.service` — `systemd` unit template for 24/7 VPS camera monitoring
- `configs/train.yaml` — EDA-calibrated 960 px multi-scale training hyperparameters
- `configs/finetune_1280.yaml` — Stage 2 1280 px native-frame refinement hyperparameters
- `scripts/verify_dataset.py` — SHA-256, `dHash`, box geometry, `80:15:5` ratio, and split-isolation verifier
- `scripts/eda.py` — pre-training exploratory data analysis and diagnostic chart generator
- `scripts/train.py` — training launcher with optional `--exclude-noncommercial` filtering
- `scripts/evaluate.py` — slice-level evaluator on `valid` and `test` holdouts
- `docs/` — [architecture](docs/architecture.md), [dataset specification](docs/dataset.md), and [field testing plan](docs/field-testing.md)
- `tests/` — unit tests for the CLI, dataset verifier, EDA, and training/evaluation helpers
- `data/`, `models/`, `outputs/` — local gitignored workspace directories
