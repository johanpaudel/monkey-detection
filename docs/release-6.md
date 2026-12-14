# Pokhara monkey detection · Dataset release 6

[EDA dashboard](eda-release-6.svg) · [Summary counts](eda-release-6.json) · [Detailed analysis](eda-release-6-deep.json) · [Local data guide](../data/README.md)

Release 6 adds **1,071 monkey images and 1,717 backgrounds** for training. It sets aside 104 older records, giving a net increase of **2,684 images**, including **1,002 more monkey images**. Every retained prior record keeps its old split. The release contains real photographs and camera frames. No augmented copies count toward the increase.

![Release 6 training balance, source contributions and coverage](eda-release-6.svg)

## Active training selection

The current training configuration reads `train.txt`. The inventory table, EDA dashboard and historical comparison below describe the original pool before sampling.

| Selection | Monkey | Hard negatives | Easy negatives | Total |
|---|---:|---:|---:|---:|
| Default | 2,509 | 470 | 157 | 3,136 |
| Without legacy images | 1,650 | 310 | 103 | 2,063 |

Both lists approximate 80/15/5 with whole images. Scene tags estimate difficulty. Animal, person and wildlife camera distractors count as hard negatives. Fields, crops and building-only tags count as easy negatives. These categories have yet to be validated against detector errors. The default list keeps every training positive and leaves 1,882 background images in reserve. The validation and test splits are unchanged.

Run `python -B scripts/training_mix.py` from the project root to regenerate the default list. Both Stage 1 modes apply the same ratios after any requested exclusions.

## What to use

Use `data/unified/data.yaml` locally. Open `data/unified/review.html`, then choose **Coverage → New monkey images** to inspect the additions. Choose **Draft annotations** to audit provisional labels. The [prior release](release-5.md) remains available locally at `data/raw/release-5/`.

| Split | Monkey present | Background | Images | Monkey boxes |
|---|---:|---:|---:|---:|
| Train | 2,509 | 2,509 | 5,018 | 3,424 |
| Validation | 267 | 286 | 553 | 477 |
| Test | 233 | 1,131 | 1,364 | 321 |
| Research only | 613 | 0 | 613 | 1,043 |
| **All** | **3,622** | **3,926** | **7,548** | **5,265** |

One detection class, `monkey`, covers all target boxes. Empty labels represent screened backgrounds, including fields, people, dogs and livestock. The archived training pool uses a 1∶1 image ratio without repeating examples. Validation and test keep the distribution of surviving records for measuring misses and false alarms. Research records remain outside the 6,935 non-research records.

## Where the additions came from

| Source | Monkey present | Background | How labels were obtained |
|---|---:|---:|---|
| [WCS Camera Traps](https://lila.science/datasets/wcscameratraps) | 339 | 357 | Image-level boxes from Indonesia and Laos, one frame per new sequence |
| [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) with [Intruder Detection](https://www.kaggle.com/datasets/tarunbisht11/intruder-detection) | 306 | 559 | Reconciled annotations with original photo IDs and attribution |
| [MacaquePose](https://www.pri.kyoto-u.ac.jp/datasets/macaquepose/index.html) | 275 | 0 | Individual polygon bounds from the Open Images subset |
| [iNaturalist](https://www.inaturalist.org/) | 151 | 0 | Research-grade observations, screened model proposals and manual corrections kept as drafts |
| [AgriField-40K](https://huggingface.co/datasets/dtu-pcas/AgriField-40K) | 0 | 253 | Spaced agricultural scenes outside previously sampled index blocks |
| [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) outdoor scenes | 0 | 548 | Additional animals, livestock and outdoor backgrounds |

The new WCS imagery supplies wildlife examples. Only four new positive frames have a WCS timestamp outside 06:00–17:59. The 253 field scenes provide negative examples for training. This release adds no verified Pokhara municipal CCTV or confirmed local crop raids. Two new iNaturalist photos have a Nepal place tag.

## Quality checks and limitations

- The six candidate lists contain 5,952 records. Thumbnail screening advanced 3,355 to automated checks. Those checks discarded 186 similar images, 15 previously seen records, 17 box-size failures and five exposure failures. A further 344 backgrounds stayed in reserve to keep training balanced.
- The audit of release 5 removed 41 test records linked to photographers in other splits, five test records with rotation flags, 36 non-target or depicted subjects and 22 ambiguous or incomplete annotations. These are mutually exclusive counts by primary reason. The affected rows span three training, five validation and 96 test images. No test record was moved into training. Re-evaluate historical models on the revised holdouts before comparing results.
- The verifier checks paired filenames, image decoding, SHA-256, normal and mirrored perceptual hashes, EXIF orientation, YOLO bounds and class, group and contributor separation and restricted licenses. A second audit checks Flickr account paths where available and confirms no pair of boxes within an image has IoU above 0.80. Perceptual hashing uses a dHash distance threshold of four. Similar scenes and uncredited duplicates can still escape these checks.
- Training has 542 images with draft labels. Validation and test have zero marked drafts. Thumbnail screening can miss small or occluded animals. Independent full-resolution review is still needed for drafts, crowded frames and possible false negatives.
- Training images containing monkeys with mean brightness below 55 increased from 16 to 51. Boxes below 1% of image area increased from 181 to 187. Only 21 boxes fall below 32 pixels in height after scaling to a 640-pixel input, unchanged since release 5. Edge coverage fell from 7.59% to 5.46% of training boxes. These gaps matter for distant and newly entering monkeys.
- Seven active images had a brightness standard deviation under 10 at 64 × 64 pixels. Visual inspection showed six dark wildlife backgrounds and a bird against uniform sky. All seven remain as negatives. One additional low-contrast monkey image is confined to research.

## Species mix and original training pools

Only 543 of the 2,509 training positives carry one of the three regional target tags. The rest include other macaques and unassigned species. Species tags describe images. They cannot establish the local population or encounter rate.

| Training selection | Positive images | Backgrounds | Rhesus | Assamese | Langur |
|---|---:|---:|---:|---:|---:|
| All training data | 2,509 | 2,509 | 434 | 79 | 30 |
| Optional view without legacy images | 1,650 | 1,650 | 303 | 79 | 26 |

The optional view omits 724 legacy images with distorted proportions. It caps newly added regional species examples against the [release 5 sampling target](release-5.md) and selects backgrounds deterministically. Among those 408 tagged positives the shares are 74.26%, 19.36% and 6.37%. The complete training set has corresponding shares of 79.93%, 14.55% and 5.52%. The current filtered view retains these positives and uses a list of paths into the same unified directory.

## Repeat the audit

From the repository root with the local data, archived releases and project dependencies available, run the following commands. The last command only builds a training list and prints the selected configuration.

```sh
python -B scripts/unify.py verify
python -B scripts/eda_release6.py
python -B scripts/train_stage1.py --exclude-legacy --dry-run
```

To reproduce the staged build from the frozen local inputs in `data/raw/expansion/r6/`, run `python -B scripts/release6.py` with an unused `data/cache/release6/` destination, then `python -B scripts/eda_release6.py --stage`. The build uses the archived manifests, Open Images test metadata, the reviewed photo hashes in `scripts/release6_review.json` and the prior review decisions in `scripts/release6_quarantine.json`. It verifies the staged pairs before the active folder is changed. Preserve the original input files and release 5 for reproducibility.

For a fresh collection, `scripts/fetch_release6.py` supports `index`, `wcs`, `oid`, `kyoto`, `farm` and `rural`. It relies on the earlier local indexes. `scripts/observations6.py` collects observations and its `propose` mode uses local YOLO-World weights. `scripts/review_release6.py` produces numbered contact sheets. Use an isolated copy for new downloads because online results change. Screen new images before adding their hashes and any box corrections.

Photos, full credits, the local gallery and model weights remain outside Git. See the local manifest and NOTICE for attribution and source-specific terms. Component permissions, including those for agricultural images, require review before redistribution or municipal use. This release measures dataset quality only. No model was trained or field-tested.
