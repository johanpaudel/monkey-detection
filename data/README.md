# Local data guide

Open [the local gallery](unified/review.html) and choose **Coverage → Monkeys only** for annotated positives or **Coverage → New in release 5** for Release 5 additions. Read [the release 5 summary](../docs/release-5.md) and [the release 4 report](../docs/eda-release-4-report.md). The single active entry point is `unified/data.yaml`. Only this guide belongs in version control under `data/`.

| Folder | Contents |
|---|---|
| `unified/` | `4,864` pairs in one manifest (`4,251` in `data.yaml`: `2,233` train, `558` validation, `1,460` test; `0` unreviewed drafts in validation/test). The `613` noncommercial `research` examples remain outside `data.yaml`. |
| `raw/` | Release 1–4 snapshots (`release-1/` through `release-4/`), `field_collection/` sources and photo reviews, `expansion/` downloads (`wcs_r5/`, `assamese_r5/`), conservation downloads including PriMAT, original Roboflow splits in `legacy/`, Kyoto and field subsets, and public indexes. Keep intact. |
| `review/` | Nepal and farm images, attribution records and provisional Nepal rectangles. Unboxed images must never become empty labels by default. |
| `research/` | Source-specific curation inputs and their credits, including WCS, PriMAT and `checks/`. Use the active manifest for final splits and counts. |
| `cache/` | Intermediate screening decisions, contact sheets (`r5_sheets/`), Stage-1 filtered manifests, and verification caches. |

Run `python -B scripts/unify.py verify` from the project root to verify SHA-256 digests, EXIF orientation `1`, geometry bounds, duplicate-box checks, and split/license isolation across all `4,864` records.
