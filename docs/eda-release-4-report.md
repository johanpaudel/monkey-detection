# Release 4 Review, Exploratory Data Analysis & Next Steps

14 December 2026 · Pokhara Monkey Detection

This report reviews the Release 4 dataset updates in `data/unified/` (`4,973` total records; `4,360` active `default` records in [data.yaml](../data/unified/data.yaml) + `613` noncommercial `research` records) and `data/raw/field_collection/` (`1,025` screened downloads), summarizes the deep EDA saved in [eda-release-4-deep.json](eda-release-4-deep.json), and lays out prioritized next steps.

![Pokhara monkey detection Release 4 EDA](eda-release-4.svg)

---

## 1. Review of Release 4 Updates

### Verification & Integrity
- **Dataset verification (`py -B scripts/unify.py verify`):** Passed on all `4,973` image–label pairs (SHA-256 digests, EXIF orientation `1`, normalized YOLO geometry bounds, no remaining `dHash <= 4` cross-split mirrors/duplicates, `NC` license isolation in `research/`, and isolation of observation, sequence, and contributor IDs).
- **Unit tests (`tests/`):** All `18` tests pass across `test_cli.py`, `test_dataset.py`, and `test_field_release.py`.

### What Improved in Release 4
1. **Strict baseline immutability & honest species tags:** All `4,158` Release 3 records kept their exact UIDs, digests, boxes, and split assignments (`data/raw/release-3/` archived intact). Keyword-only `kyoto_oid` species guesses (`54` images) were conservatively reverted to `unspecified` with `previous_species_tag` preserved.
2. **Targeted Nepal & regional expansion (`+815` positives, `+1,133` boxes):** From `1,025` downloaded JPEGs in `data/raw/field_collection/` (`408` iNaturalist, `196` regional, `333` Wikimedia temples/searches, `24` night, `83` site/farm searches), screening kept `709` new photo positives (`427` YOLOWorld proposals, `282` manual rectangles) plus `106` new `PriMAT` video frames (`211` total frames across `24` clips).
3. **Critical Pokhara-relevant additions:**
   - **Pokhara / Kaski coverage:** `25` Pokhara-vicinity images (`16` rhesus, `6` Assamese, `3` langur; `3` in `test`, `22` in `research`), `32` wider Kaski search images (`2` in `train`, `30` in `research`), plus `3` inspection-only originals in `data/review/pokhara/`.
   - **Nepal camera traps & temple urban sites:** `41` Nepal forest camera-trap photos (`research`), `174` Kathmandu temple images (`Swayambhunath`: `131`, `Pashupatinath`: `43`), `6` visible-monkey night photos (`5` low-light/night in `research`, `1` in `train`), and `87` new small boxes (`<1%` of frame) bringing small boxes to `369` total (`244` in `default`, `125` in `research`).
4. **Dual offline review tooling:** Both [data/unified/review.html](../data/unified/review.html) and [data/raw/field_collection/catalog.html](../data/raw/field_collection/catalog.html) render locally with scene, species, and release filters.

---

## 2. Quantitative EDA Summary

### Release Progression & Partition Breakdown

| Snapshot | Train | Valid | Test | Default YAML | Research (`NC`) | All Images | Positives | Backgrounds | Total Boxes | Boxes `<1%` | Drafts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Release 1 | 2,766 | 698 | 1,131 | 4,595 | 0 | 4,595 | 2,939 | 1,656 | 3,878 | 149 | 0 |
| Release 2 | 2,275 | 742 | 1,307 | 4,324 | 142 | 4,466 | 2,655 | 1,811 | 3,700 | 280 | 178 |
| Release 3 | 2,444 | 260 | 1,312 | 4,016 | 142 | 4,158 | 1,914 | 2,244 | 3,188 | 282 | 291 |
| **Release 4** | **2,770** | **268** | **1,322** | **4,360** | **613** | **4,973** | **2,729** | **2,244** | **4,321** | **369** | **1,000** |

### Geometry, Scale, Spatial & Photometric Profile (Release 4)

| Metric | `train` | `valid` | `test` | `default` | `research` |
|---|---:|---:|---:|---:|---:|
| Positives / Backgrounds | 1,720 / 1,050 | 117 / 151 | 279 / 1,043 | 2,116 / 2,244 | 613 / 0 |
| Image short-side `p50` (px) | 640 | 683 | 768 | 683 | 768 |
| Square `1:1` images (`0.98–1.02`) | **43.5%** (`1,204`) | **1.9%** (`5`) | **5.7%** (`75`) | **29.5%** (`1,284`) | **1.6%** (`10`) |
| Widescreen (`>=16:9`) images | 176 | 30 | 52 | 258 | 260 |
| Box area `p25 / p50 / p75` (%) | 5.60 / 15.20 / 28.22 | 4.94 / 11.82 / 21.21 | 1.00 / 15.96 / 43.30 | 5.20 / 14.99 / 28.78 | 1.98 / 4.34 / 11.46 |
| Tiny (`<0.25%`) + Small (`0.25–1%`) boxes | 15 + 110 (`4.7%`) | 1 + 20 (`8.5%`) | 18 + 80 (`25.1%`) | 34 + 210 (`7.4%`) | 14 + 111 (`12.0%`) |
| Box height `<32 px` at `imgsz=640` | **10 (`0.38%`)** | 2 (`0.81%`) | 24 (`6.14%`) | 36 (`1.10%`) | 35 (`3.36%`) |
| Box height `<32 px` at `imgsz=1280` | 2 (`0.08%`) | 0 (`0.0%`) | 3 (`0.77%`) | 5 (`0.15%`) | 1 (`0.10%`) |
| Edge-touching / truncated boxes | 465 (`17.6%`) | 39 (`15.7%`) | 134 (`34.3%`) | 638 (`19.5%`) | 100 (`9.6%`) |
| Center `[0.25..0.75]^2` box share | **79.4%** | **73.0%** | **82.6%** | **79.3%** | **72.2%** |
| Outer `15%` border box share | 5.7% | 5.2% | 9.0% | 6.0% | 12.6% |
| Dark (`luma < 55`) pos / bg | 15 / 57 (`79.2%` bg) | 1 / 8 (`88.9%` bg) | 8 / 46 (`85.2%` bg) | 24 / 111 (`82.2%` bg) | 14 / 0 |
| Monochrome/IR pos / bg | 23 / 17 | 0 / 4 (`100%` bg) | 1 / 37 (`97.4%` bg) | 24 / 58 (`70.7%` bg) | 6 / 0 |

---

## 3. Seven Critical Findings from the EDA

1. **Duplicate Proposal Bug in `valid` + Large Draft Debt (`1,000` drafts):**
   - Intra-image overlap checks flagged `exp_inat_210344437` in `valid` with an `IoU = 0.991` duplicate box on the same langur (`[0.3890, 0.6093, 0.1882, 0.4218]` vs `[0.3888, 0.6106, 0.1885, 0.4244]`), likely from two YOLOWorld prompt classes hitting the same animal.
   - `10` other pairs sit in `0.50 < IoU <= 0.70` and `1` pair (`small_00dc89f02d2e9c79`, `IoU = 0.718`) in `train` (mostly genuine adjacent/overlapping individuals).
   - Draft labels now represent `36.6%` of all positives (`1,000 / 2,729`), including `33` in `valid` and `71` in `test` (UIDs saved in `data/cache/eda_anomalies_r4.json`).
2. **Validation Split Bottleneck & Cross-Split Landmark Overlap:**
   - `field_release.py` placed unseen open contributors into `train` (`+326` train vs `+8` valid), leaving `valid` at just **`268` images (`6.15%` of `default`)** with only `4` langurs, `14` Assamese macaques, `4` Nepal images, and `0` monochrome positives — too thin for stable checkpoint selection or species-level early stopping.
   - `Swayambhunath` appears in both `train` (`130` images) and `valid` (`1` image: `field4_commons_80635656`).
3. **Small-Object Scale Cliff vs. Pokhara Municipal CCTV:**
   - At `imgsz=640`, **`94.5%` (`2,495 / 2,639`)** of `train` boxes are `>=64 px` tall and only `10` (`0.38%`) are `<32 px` tall, whereas `test` has `25.1%` boxes `<1%` area (`24` boxes `<32 px`). As `docs/pokhara-methodology.md` notes, a 1080p CCTV monkey at 25–40 m is ~18–36 native pixels tall (`6–12 px` at `640`, `12–24 px` at `1280`).
4. **Severe Photographer Center Bias (`79.3%` in center 25% of frame):**
   - Only `5.7%` of `train` boxes lie in the outer `15%` border where monkeys first enter rooftop, wall, or crop-edge CCTV views.
5. **Aspect-Ratio & Source Domain Shift Across Splits:**
   - `43.5%` of `train` images are `1:1` square (`724` `legacy` + `245` `field`) compared to `1.9%` in `valid` and `5.7%` in `test`. Meanwhile, `94.5%` (`986 / 1,043`) of `test` backgrounds come from a single source (`intruder`), which can mask false-positive modes on agricultural or temple backgrounds.
6. **Dark & Monochrome/IR Negative Shortcut Risk:**
   - `79.2%` of dark `train` frames (`luma < 55`), `88.9%` of dark `valid` frames, and **`97.4%` (`37 / 38`)** of monochrome/IR `test` frames are empty backgrounds. Without explicit low-light/grayscale augmentation on positives, detectors can learn a shortcut equating dark/monochrome frames with "no monkey".
7. **Legal Split Asymmetry (`Default` vs `Research`):**
   - Release 4 expanded `train+valid` to `583` rhesus (`81.4%`), `89` Assamese (`12.4%`), and `44` langur (`6.2%`) tagged positives, with `0` *Semnopithecus hector*.
   - Meanwhile, `research` (`613` `NC` images) concentrates **`69.2%` (`236 / 341`)** of all *M. assamensis*, **`77.9%` (`272 / 349`)** of all langurs (`45 / 45` *S. hector*), `22 / 25` Pokhara-vicinity images, `41 / 41` Nepal camera traps, and `24` `PriMAT` video clips.

---

## 4. Recommended Next Steps (Prioritized)

### Priority 1 — Quick Data Hygiene Before Training (Release 4.1 Patch)
1. **Fix duplicate box & audit `valid`/`test` drafts:** Remove the duplicate box on `exp_inat_210344437` (`valid`, `IoU = 0.991`), and inspect full-resolution boxes on the `33` `valid` and `71` `test` draft UIDs listed in `data/cache/eda_anomalies_r4.json`.
2. **Expand & isolate `valid`:** Deterministically move ~`15–20%` of multi-image open-licensed `train` contributor groups (plus move `field4_commons_80635656` or keep all `Swayambhunath` in one split) so `valid` reaches `~450–500` images with meaningful counts of Nepal sites, langurs, Assamese macaques, and dark/monochrome scenes.

### Priority 2 — Build a Read-Only Sliced Evaluation Harness (`scripts/evaluate_slices.py`)
Keep `research/` strictly out of training weights (`NC` boundary), and evaluate every trained checkpoint across targeted diagnostic slices:
- `default` `valid` and `test` overall + per-species (*M. mulatta*, *M. assamensis*, *S. schistaceus*, *S. hector*),
- `box_height_px` bands (`<32 px`, `32–63 px`, `>=64 px`) and `<1%` frame area,
- `research` local/operational stress slices: `Pokhara/Kaski (52)`, `Nepal camera traps (41)`, `PriMAT 24-clip tracking (211)`, and `low-light / monochrome`.

### Priority 3 — Stage-1 Training & Ablations (Using Findings Above)
1. **Resolution & aspect ratio:** Train at **`imgsz=960` and `1280`** with aspect-ratio-preserving letterboxing (`rect=True` during validation), benchmarking against `640`.
2. **Augmentations targeting EDA gaps:** Enable `mosaic=1.0`, aggressive scale-down (`scale=0.6–0.7`) and `translate=0.2` (to generate `<32 px` monkeys and break the `79.3%` center bias), plus brightness/contrast/grayscale augmentation on positive batches to break the `79–97%` dark/monochrome negative shortcut.
3. **Class/species balancing & `legacy` ablation:** Upweight `Macaca assamensis` and `Semnopithecus` training samples (or use repeat sampling) to counter the `81.4%` Rhesus skew, and run a controlled ablation comparing **with vs. without** the `724` square `legacy` Roboflow images on small-target and non-square validation recall.

### Priority 4 — Inference Hardening & Pokhara 1-Site Silent Pilot
1. **Temporal filtering & zones:** Add `ByteTrack`/`BoT-SORT` multi-frame track persistence (require $N$ detections in $M$ frames before raising an event), static ROI polygon masking, and per-troop alert cooldowns to `src/monkey_detector/`.
2. **Collect real Pokhara CCTV footage:** Follow [pokhara-methodology.md](pokhara-methodology.md) and [field-testing.md](field-testing.md) on 1–2 pilot cameras (e.g., Pumdibhumdi / Lamachaur) to capture continuous `16:9` RTSP footage at 5–40 m, dawn/dusk/monsoon/IR, and `50–100` empty hours for site-matched hard-negative mining before any resident-facing alerts.
