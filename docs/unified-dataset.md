# Pokhara monkey detection dataset · development release 1

Archived under `data/raw/release-1/`. The current [release 2 report](release-2.md) covers the active configuration. This document describes the 13 December 2026 base snapshot and its original build. The manifest records source, original filename, disposition, split, original SHA-256, cluster, boxes and output ID. See [aggregate EDA](eda.json) for base counts and the [pilot protocol](pokhara-methodology.md) for field validation.

![Distribution of images and small targets](eda.svg)

## Results

| Split | Images | With monkeys | Candidate backgrounds | Boxes | Boxes under 1% area | Median area |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2,766 | 2,194 | 572 | 3,018 | 148 | 19.82% |
| Validation | 698 | 600 | 98 | 670 | 0 | 34.62% |
| Test | 1,131 | 145 | 986 | 190 | 1 | 43.10% |
| **All** | **4,595** | **2,939** | **1,656** | **3,878** | **149** | **23.19%** |

The verifier decoded all 4,595 exported JPEGs, matched every label to its manifest entry, checked box bounds and found no remaining cross-split match under the specified hash rules. All 460 multi-monkey images are included in the positive counts.

**What improved.** The training split now contains 572 background candidates (20.7%), up from zero. Of these, 225 are animal distractor scenes and 347 are agricultural. The latter include 49 rice, 48 wheat, 45 sugarcane, 43 maize, 43 jute, 44 mixed crop test photos and 75 additional field views. Rhesus macaques have 1,200 known-source examples split across two zoos.

**What got harder.** The share of training boxes below 1% of the frame fell from 6.4% to 4.9%. Only 23 training boxes cover less than 0.25%. The two zoo subsets have no boxes below 1%. A strong validation result could therefore hide poor performance on distant animals. The main test has 87.2% candidate negatives but only one small target. Use it to investigate false positives, then measure small targets on separate video and unseen local cameras. Frame-level false positives cannot be converted into false alerts per day here.

**Legacy retention.** From 10,949 images, 1,410 remain in training. The disjoint decisions were 1,263 low-resolution images, 800 extreme close-ups, 291 dark-corner views, two boxes failing the size or bounds check, 1,337 entries from excluded visual clusters and 5,846 other redundant entries. A cluster exclusion can remove many copies of one reviewed example. The original dataset and local decision records allow these choices to be revisited.

## How to interpret this release

The data supports detector development. There are no verified Pokhara municipal streams, timed local visits or measured camera-hours. **No precision, recall or false-alert claims follow from this analysis.** Crop scenes are real agricultural backgrounds. They do not demonstrate detection of a monkey inside those fields.

## Inputs and rights

| Input | What was acquired and how it was used |
|---|---|
| [Roboflow Monkey v2](https://universe.roboflow.com/aaa-bpy7y/monkey-8wuhp/dataset/2) | Existing 10,949 images across three original splits. Recombined for cleaning and used only for training. Export states CC BY 4.0. Some photos may have third-party stock, news or other restrictions. |
| [MacaquePose](https://www.pri.kyoto-u.ac.jp/datasets/macaquepose/index.html) · [Labuguen et al.](https://doi.org/10.3389/fnbeh.2020.581154) | 600 smallest compressed JPEGs per rhesus site, ZooC and ZooD, from v1. Converted all polygons per individual into one enclosing rectangle. Readme lists CC BY 2.0 images and CC BY 4.0 annotations. File-size selection favors compressible views and does not represent all 5,208 rhesus photos. |
| [YOLO Animal Detection Small](https://www.kaggle.com/datasets/tarunbisht11/yolo-animal-detection-small) · Tarun Bisht | 520 photos, CSV boxes. Cats and dogs provide distractors. Kaggle lists CC BY 4.0. |
| [Intruder Detection](https://www.kaggle.com/datasets/tarunbisht11/intruder-detection) · Tarun Bisht | 1,131 complete test images from the first 350 MB of the archive plus CSV labels, checked against ZIP CRCs. Contains people, cats, dogs and monkeys. Kaggle lists Open Database and Database Contents terms. Check image-level rights independently. |
| [Agriculture Crop Images](https://www.kaggle.com/datasets/aman2000jaiswal/agriculture-crop-images) · Aman Jaiswal | 1,106 image entries. Excluded the 804-entry augmented kag2 folder. Reviewed contact sheets of 302 candidates spanning maize, paddy, jute, wheat and sugarcane, including mixed test photos. Kaggle lists Other. Obtain clearance before use beyond private evaluation. |
| [AgriField-40K](https://huggingface.co/datasets/dtu-pcas/AgriField-40K) · [Tzouras et al.](https://arxiv.org/abs/2608.07984) | 400 public preview images from four 100-row windows starting at 0, 8,000, 16,000 and 24,000 in train. Retained every fifth candidate before filtering to limit redundant overhead crop textures. Includes seedlings, sunflowers and grassy plots. CC BY-SA 4.0 compilation with source-specific terms. |
| [PriMAT](https://doi.org/10.25625/CMQY0Q) · Richard Vogg · [study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347669) | Separate Assamese macaque evaluation tar, file 128223. CC BY-NC-SA 4.0. Verified repository MD5. No video frames in the unified set. |
| [Macaque Monkey Images](https://www.kaggle.com/datasets/chathinirathnayake/macaque-monkey-images) · Chathini Rathnayake | 773 decoded, byte-distinct JPEGs, median dimensions 1,280 × 720. No boxes. Separate annotation pool, excluded from training and evaluation. Kaggle lists CC0. |

The mixed collection has no single verified redistribution license. Keep it private and review source permissions, attribution and derivative obligations before production training, sharing weights or publishing images. No image rights are granted by this repository.

## Cleaning and evaluation design

- Converted native boxes to normalized center coordinates, preserving aspect ratios. Exported RGB JPEGs with longest side capped at 1,600 px. Empty label files denote **candidate negatives** based on original categories and contact-sheet review. Thumbnail review can miss distant animals. Full-resolution second review remains necessary.
- Rejected invalid geometry, boxes smaller than three native pixels per side, problematic orientation metadata for positives, dimension errors, near-flat images, and very small inputs. Minimum short side was 300 px for legacy and 140 px elsewhere. Legacy filters additionally flagged mostly black corners and any box covering over 65% of the frame. These heuristics may also discard valid close encounters.
- Used the legacy base filename and 64-bit grayscale difference hashes at Hamming distance ≤4 with mirrors and extra quarter-turn fingerprints for legacy. Merged connected matches across sources. Removed groups with conflicting presence labels and groups containing reviewed exclusions. Preferred specialist sources, then higher contrast. See `scripts/exclusions.txt` for sampled legacy review decisions including rotations, unrelated primates and ambiguous scenes. This is a partial visual review. Similarity hashes can merge different scenes and miss related frames.
- Training uses ZooC, legacy, small animal images and agricultural views. Validation uses ZooD plus a deterministic subset of cat/dog negatives. Test uses only Intruder. These are development checks with strong source differences. A model can exploit background shortcuts, particularly in validation. No location or camera independence is claimed for web imagery. Do not evaluate old weights trained on the previous corpus as if these were untouched local test scenes.
- The separate PriMAT set contains 12 sequences at 1920 × 1080 and 30 fps, 4,465 frames and 12,130 active annotations. Median box area is 2.30% of the frame. 2,023 boxes (16.7%) occupy less than 1%. These adjacent frames provide roughly 149 seconds of footage, not thousands of independent sightings. Use them for research on movement and occlusion within license terms.

## Separate video benchmark

For permitted noncommercial evaluation, use `data/research/primat-research/data.yaml` with the validation split. Decoded frame totals matched the sequence metadata in all 12 videos. Sampling annotated frames every sixth frame yielded **750 images, 2,039 boxes and 340 small boxes**. The last group is concentrated in one sequence, vid_722, with 183 of the 340. Report results per clip as well as pooled. These frames have no independent negative control and do not replace local field testing. Keep them out of training.

## Rebuild locally

Use Python 3.12 with NumPy 2.3.5 and Pillow 13.0.0 as tested. Start with the original Roboflow v2 under `data/raw/legacy/{train,valid,test}/{images,labels}` and a fresh output location. Run from the repository root. Some downloads use byte offsets specific to these ZIP versions. If archives change, recheck the headers and CRCs and repeat the review.

```sh
python -m pip install numpy==2.3.5 Pillow==13.0.0
python scripts/fetch_sources.py kaggle
python scripts/fetch_sources.py intruder
python scripts/fetch_sources.py kyoto
python scripts/fetch_sources.py fields
python scripts/prepare_dataset.py legacy kaggle kyoto
python scripts/rotations.py
python scripts/build_dataset.py export
python scripts/build_dataset.py verify
```

For the separate research inventory and aggregate chart, also obtain the two excluded sources above.

```sh
curl -fL https://data.goettingen-research-online.de/api/access/datafile/128223 -o data/raw/primat-eval.tar
curl -fL https://www.kaggle.com/api/v1/datasets/download/chathinirathnayake/macaque-monkey-images -o data/raw/macaque.zip
python scripts/auxiliary_eda.py
python -m pip install av==16.0.1
python scripts/primat_eval.py
python scripts/report.py
```

No images, clips, credentials or per-image records are included in Git. To reproduce counts, verify source versions and compare the generated aggregate JSON. Treat unreviewed sources as replaceable and retain the original inputs until the next release is verified.
