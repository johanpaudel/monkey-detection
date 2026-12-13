# Local data guide

Open [the local gallery](unified/review.html) to inspect boxes or read [the release 2 findings](../docs/release-2.md). The single active entry point is `unified/data.yaml`. Only this guide belongs in version control under data.

| Folder | Contents |
|---|---|
| `unified/` | 4,466 image and label pairs in one manifest. The YAML selects 2,275 train, 742 validation and 1,307 test images. The 142 noncommercial research examples remain outside the YAML. |
| `raw/` | Archived base in `release-1/`, conservation downloads, original Roboflow splits in `legacy/`, Kyoto and field subsets, and public indexes. Keep intact. |
| `review/` | Nepal and farm images, attribution records and provisional Nepal rectangles. Unboxed images must never become empty labels by default. |
| `research/` | Source-specific curation inputs and their credits, including WCS, PriMAT and `checks/`. Use the active manifest for final splits and counts. |
| `cache/` | Intermediate screening decisions and rotation hashes for verification. Rebuild intermediate JPEGs via the preparation scripts before a fresh export. |

Run `python scripts/unify.py verify` from the project root. The active `eda.json` holds counts and `duplicates.json` identifies similarity exclusions. Under each split, an ID maps to `images/<uid>.jpg` and `labels/<uid>.txt`. Keep source credits and review rights before any distribution. The 178 draft labels still need independent inspection.
