# Dataset Directory (`data/`)

Local YOLO dataset directory (images, labels, and manifests stay outside Git; see [../docs/dataset.md](../docs/dataset.md)).

## Structure

- `train/` — `5,006` images and labels (`4,005` monkey positives [80%], `751` hard negatives [15%], `250` easy negatives [5%])
- `valid/` — `553` held-out validation images and labels (`267` positives, `286` backgrounds)
- `test/` — `1,364` held-out test images and labels (`233` positives, `1,131` backgrounds)
- `data.yaml` — Ultralytics dataset configuration (`nc: 1`, `names: ['monkey']`)
- `manifest.jsonl` — per-image metadata (source, species, license, contributor/group hashes, SHA-256, `dHash`, and normalized boxes)
- `NOTICE.txt` — upstream dataset attributions and licensing summary

## Verification & EDA

```powershell
python scripts/verify_dataset.py
python scripts/eda.py --output outputs/eda_summary.json --charts-dir outputs/eda_charts
```

Optional commercial-only training view preserving the `80:15:5` ratio:

```powershell
python scripts/train.py --exclude-noncommercial --dry-run
```
