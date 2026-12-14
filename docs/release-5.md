# Pokhara Monkey Detection · Release 5 (EDA Issue Remediation)

14 December 2026 · Private development dataset

![Pokhara monkey detection Release 5 EDA](eda-release-5.svg)

Release 5 resolves the seven dataset, evaluation, training-pipeline, and inference issues identified in [eda-release-4-report.md](eda-release-4-report.md), while archiving the immutable Release 4 snapshot under `data/raw/release-4/`.

Open [review.html](../data/unified/review.html) to browse the dataset interactively and use **Coverage → New in release 5** to inspect the curated additions. Aggregate statistics are stored in [eda-release-5.json](eda-release-5.json) and [eda-release-5-deep.json](eda-release-5-deep.json).

---

## 1. Before vs. After Remediation Scorecard (Release 4 → Release 5)

| # | Release 4 Issue | Release 5 Fix & Verified Outcome |
|---|---|---|
| **1** | `IoU = 0.991` duplicate box in `valid` (`exp_inat_210344437`); `33` `valid` + `71` `test` unreviewed drafts | Added `dedup_boxes(iou_threshold=0.85)` + intra-image `IoU > 0.85` rejection in [unify.py](../scripts/unify.py); enabled `agnostic_nms=True` in [review_expansion.py](../scripts/review_expansion.py); visually audited all `valid` & `test` drafts + promoted sheets, fixed errors on `exp_inat_210344437`, `exp_inat_305214273`, `photo_64488199`, `photo_607998377`, `field4_181182837`, and `field4_174703128`. Result: **`0` duplicates `IoU > 0.80`**, **`0` `valid` drafts**, **`0` `test` drafts**. |
| **2** | Thin `valid` (`268` = `6.15%` of `default`) and `Swayambhunath` split overlap (`130` `train`, `1` `valid`) | Added `"site"` to `partition()` & `validate()` in [unify.py](../scripts/unify.py) and `identifiers()` in [field_release.py](../scripts/field_release.py), keeping `Swayambhunath` (`131`) and `Pashupatinath` (`43`) intact in `train` (**`0` cross-split sites**). Expanded `valid` to **`558` images (`13.13%` of `4,251` `default`)** with `0` `legacy` images. |
| **3** | Small-object scale cliff (`10` `train` / `2` `valid` boxes `<32 px` at `imgsz=640`) | Added `130` location-disjoint `WCS` `Macaca` camera-trap positives (`CDLA-Permissive-1.0`) + small roadside/cliff Assamese frames. `<32 px` at `640` in `train+valid` rose **`12 → 32`** (`+167%`), `<1%` area rose **`146 → 230`**, plus [pokhara_stage1.yaml](../configs/pokhara_stage1.yaml) configures `imgsz: 960`, `mosaic: 1.0`, and `scale: 0.65`. |
| **4** | Center-framing bias (`79.29%` in center quarter, `6.04%` in outer `15%` border) | Outer-`15%` border boxes rose across `default` (`6.04% → 8.29%`; `valid` `10.30%`, `train+valid` **`151 → 223`**), paired with `translate: 0.22` in [pokhara_stage1.yaml](../configs/pokhara_stage1.yaml). |
| **5** | Square `1:1` skew (`43.5%` in `train`) & single-source `test`/`valid` backgrounds (`94.5%` `intruder` in `test`; `0` `crop`/`field` in `valid`/`test`) | Stratified `crop`, `field` (`AgriField-40K`), disjoint `WCS` daytime distractors, and `openimages` distractors without crossing contributor/patch groups: `valid` now has **`77` crop/field + `65` WCS + `44` OID** backgrounds; `test` non-`intruder` backgrounds rose **`57 → 180` (`38 crop`, `42 field`, `74 WCS`, `26 OID`)**. [train_stage1.py](../scripts/train_stage1.py) `--exclude-legacy` trains on `1,509` non-legacy images (`0` squashed `legacy`; remaining `1:1` tiles are mainly natural square crop/field patches). |
| **6** | Dark (`luma < 55`) & monochrome/IR negative skew (`0` mono / `1` dark pos in `valid`) | Distributed location-disjoint `WCS` night/dusk positives + dark open positives across splits (`valid` dark pos **`1 → 7`**, `test` dark pos **`8 → 14`**, `train` dark pos **`15 → 16`**, and **`2` monochrome pos** each in `train`, `valid`, `test`), plus `apply_ir_lowlight_augment()` & `hsv_v: 0.55` in [train_stage1.py](../scripts/train_stage1.py). |
| **7** | Species drift (`81.4%` Rhesus, `0` *Semnopithecus hector* in `default`) & unevaluated `research/` (`NC`) | Rescued `12` newly boxed open *Macaca assamensis* (`data/raw/expansion/assamese_r5/`) + open *S. hector* / *S. schistaceus* (`field_obs`), recalibrating `train` (`74.23% / 19.39% / 6.38%`), `valid` (`74.07% / 19.44% / 6.48%`), and `train_valid` (**`74.20%` (`371`) Rhesus : `19.40%` (`97`) Assamese : `6.40%` (`32`) Langur**), with *Semnopithecus hector* present in both `train` (`8`) and `valid` (`2`). Built read-only [evaluate_slices.py](../scripts/evaluate_slices.py). |

---

## 2. Release 5 Partition & Species Summary

| Partition | Images | Positives | Backgrounds | Boxes | Boxes `<1%` | Drafts | Key Species Counts |
|---|---:|---:|---:|---:|---:|---:|---|
| `train` | 2,233 | 1,441 | 792 | 2,252 | 181 | 391 | 291 Rhesus, 76 Assamese, 17 *S. schistaceus*, 8 *S. hector* |
| `valid` | 558 | 272 | 286 | 505 | 49 | **0** | 80 Rhesus, 21 Assamese, 5 *S. schistaceus*, 2 *S. hector* |
| `test` | 1,460 | 294 | 1,166 | 414 | 103 | **0** | 32 Rhesus, 16 Assamese, 31 *S. schistaceus*, 2 *S. entellus* |
| **`default` (`data.yaml`)** | **4,251** | **2,007** | **2,244** | **3,171** | **333** | **391** | **403 Rhesus, 113 Assamese, 65 Langur** |
| `research` (`NC` holdout) | 613 | 613 | 0 | 1,043 | 125 | 402 | 236 Assamese, 227 *S. schistaceus*, 45 *S. hector* |
| **Total** | **4,864** | **2,620** | **2,244** | **4,214** | **458** | **793** | Strictly noncommercial-isolated in `research/` |

---

## 3. Tooling & Reproduction Commands

```powershell
# Verify dataset hashes, geometry bounds, no IoU > 0.85 duplicates, and site/contributor/NC isolation
python -B scripts/unify.py verify

# Dry-run Stage-1 training list (excludes 724 squashed legacy frames and all NC research records)
python -B scripts/train_stage1.py --dry-run --exclude-legacy

# Read-only sliced evaluation (covers valid, test, and noncommercial research stress slices)
python -B scripts/evaluate_slices.py --model runs/detect/train/weights/best.pt --imgsz 960

# Video / RTSP inference with ROI polygon filtering and N-of-M temporal alert cooldown
$env:PYTHONPATH="src"; python -B -m monkey_detector --model best.pt --source video.mp4 --min-hits 3 --window 5 --cooldown-seconds 30 --roi "0.1,0.3;0.9,0.3;0.9,1.0;0.1,1.0"
```
