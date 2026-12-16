# Monkey Detection

Single-class (`0: monkey`) YOLO object detection pipeline and local camera inference CLI built for Pokhara Metropolitan City crop-raiding and urban monkey monitoring.

## Municipal app · local demonstration

See [Windows setup, Android and web, tests, walkthrough and shutdown](docs/municipal-demo.md) and [architecture, risks and pilot plan](docs/municipal-operations.md). The Flutter app in `mobile/` uses the FastAPI service in `backend/`. The demo uses generated frames, simulated sign-in and a local alert recorder. It requires no camera, weights or GPU. Keep it on loopback.

From a prepared checkout, start with `.\backend\demo.ps1` and open [Pokhara Watch](http://127.0.0.1:8000/). Sign in separately as `municipal`, `asha` or `bimal`. Stop with Ctrl+C. See `infrastructure/` for optional Compose and planning templates. The following sections describe the separate AI pipeline.

## Dataset Summary

The local dataset is organized in a standard three-split YOLO layout (`data/train`, `data/valid`, `data/test`) with **7,340** verified image-label pairs and **6,694** bounding boxes. See [docs/dataset.md](docs/dataset.md) and [data/README.md](data/README.md) for species coverage, licensing terms, and verification guarantees.

| Split | Images | Monkey Positives | Negatives | Bounding Boxes | Notes |
|---|---:|---:|---:|---:|---|
| `train` | 5,423 | 4,338 (80%) | 1,085 (15% hard / 5% easy) | 5,896 | Balanced training pool across regional and congeneric species |
| `valid` | 553 | 267 | 286 | 477 | Contributor, group, sequence, and site-isolated; zero draft boxes |
| `test` | 1,364 | 233 | 1,131 | 321 | Held-out evaluation including static camera-trap & intruder scenes |
| **Total** | **7,340** | **4,838** | **2,502** | **6,694** | Verified deduplicated (`dHash` & `SHA-256`) and split-isolated |

## Installation

Python 3.10+ is required. Create a virtual environment and install the package:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

To run dataset verification checks (`numpy` and `Pillow`):

```powershell
python -m pip install -e ".[dataset]"
```

## Training & Evaluation

1. Verify dataset integrity, labels, hashes, and split isolation:
   ```powershell
   python scripts/verify_dataset.py
   ```
2. Launch YOLO training using [configs/train.yaml](configs/train.yaml):
   ```powershell
   python scripts/train.py --model yolo11s.pt
   ```
   Optional filters preserve the `80:15:5` positive-to-background ratio dynamically:
   - `--exclude-legacy`: drop `1:1` squashed legacy `640x640` images
   - `--exclude-noncommercial`: exclude `CC BY-NC` / `CC BY-NC-SA` training images
   - `--dry-run`: validate paths, counts, and hyperparameters without launching training
3. Evaluate trained weights by species, pixel scale (`<32 px`, `32-63 px`, `>=64 px`), spatial zone, lighting/IR, and background source:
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

For RTSP feeds, pass credentials via environment variable rather than shell arguments:

```powershell
$env:CAMERA_URL = "rtsp://user:password@camera-address/stream"
python -m monkey_detector --model models/best.pt --source-env CAMERA_URL --output outputs `
  --roi "0.0,0.4;1.0,0.4;1.0,1.0;0.0,1.0" --min-hits 2 --window 3 --cooldown-seconds 30
```

## Repository Layout

- `src/monkey_detector/` — inference CLI, polygon ROI filtering, and temporal alert debouncing
- `configs/train.yaml` — default 960 px multi-scale training hyperparameters
- `scripts/verify_dataset.py` — SHA-256, `dHash`, box geometry, `80:15:5` ratio, and split-isolation verifier
- `scripts/train.py` — training launcher with optional `--exclude-legacy` and `--exclude-noncommercial` views
- `scripts/evaluate.py` — slice-level evaluator on `valid` and `test` holdouts
- `docs/` — [architecture](docs/architecture.md), [dataset specification](docs/dataset.md), and [field testing plan](docs/field-testing.md)
- `tests/` — unit tests for the CLI, dataset verifier, and training/evaluation helpers
- `data/`, `models/`, `outputs/` — local gitignored workspace directories
