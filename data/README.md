# Local data guide

Use **`unified/`** for the full local dataset. Open [the gallery](unified/review.html) and choose **Coverage → New monkey images** for new positives or **Monkeys only** for all positives. The only active configuration is [unified/data.yaml](unified/data.yaml). See the [release report](../docs/release-6.md) and [EDA](../docs/eda-release-6.svg). Only this guide is versioned under `data/`.

| Folder | Contents |
|---|---|
| `unified/` | 7,548 image–label pairs. The active configuration selects 3,136 train, 553 validation and 1,364 test images. A further 613 research images are excluded. |
| `raw/` | Archived releases 1–5, original sources, indexes and the frozen release 6 candidate files in `expansion/r6/`. These support review and rebuilding. |
| `review/` | Nepal and farm images, attribution records and provisional Nepal rectangles. Unboxed images must never become empty labels by default. |
| `research/` | Source-specific curation inputs and their credits, including WCS, PriMAT and `checks/`. Use the active manifest for final splits and counts. |
| `cache/` | Contact sheets, feature caches, staging area and optional filtered training lists. |

An empty label is intentional for a screened background. Animals, fields and other distractions help test false alarms. The detector has one target class, `monkey`. The training folder retains 5,018 images. The active `train.txt` selects 2,509 positives, 470 hard negatives and 157 easy negatives. Rebuild it with `python -B scripts/training_mix.py` from the project root. The evaluation splits keep their own prevalence.

Run `python -B scripts/unify.py verify` from the project root to check hashes, EXIF orientation, image and label correspondence, box geometry and split isolation across all 7,548 records. Run `python -B scripts/eda_release6.py` to repeat the release-specific checks, including photographer overlap and class balance.
