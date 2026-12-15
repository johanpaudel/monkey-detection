# Dataset Specification

The local dataset in `data/` provides **7,340** single-class (`0: monkey`) image-label pairs across standard `train`, `valid`, and `test` splits (`6,694` bounding boxes).

## Split Breakdown

| Split | Images | Monkey Positives | Backgrounds | Bounding Boxes | Boxes `<1%` Area | Draft Labels | Noncommercial (`NC`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 5,423 | 4,338 | 1,085 | 5,896 | 335 | 2,058 | 613 |
| `valid` | 553 | 267 | 286 | 477 | 49 | 0 | 0 |
| `test` | 1,364 | 233 | 1,131 | 321 | 102 | 0 | 0 |
| **Total** | **7,340** | **4,838** | **2,502** | **6,694** | **486** | **2,058** | **613** |

### Training Split Composition (`80 : 15 : 5`)

The `5,423` training images follow an **80% monkey / 15% hard negative / 5% easy negative** distribution:

- **Monkey positives (`4,338` images, 79.99%):** Regional crop-raiding species, nighttime/IR observations, camera traps, and Asian congeneric macaque and langur scenes.
- **Hard negatives (`814` images, 15.01%):** Scenes containing visually confounding animals, people, or dense camera-trap foliage from `WCS`, `SWG`, `small` distractors, and `openimages` animal/person frames.
- **Easy negatives (`271` images, 5.00%):** Static empty farmland, crop plots, porches, and building facades (`field`, `crop`, and `openimages` `house`/`porch`/`building` scenes).

Optional filtered training views preserve the `80:15:5` target automatically:

```powershell
python scripts/train.py --exclude-legacy --dry-run
python scripts/train.py --exclude-legacy --exclude-noncommercial --dry-run
```

## Species Coverage

Primary target conflict species in Pokhara and Kaski District are represented alongside morphologically related South and East Asian macaques and gray langurs (`4,838` positive images total):

| Group / Species | Positive Images |
|---|---:|
| *Macaca mulatta* (Rhesus macaque) | 762 |
| *Macaca nemestrina* (Southern pig-tailed macaque) | 604 |
| *Macaca assamensis* (Assamese macaque) | 356 |
| *Semnopithecus schistaceus* (Nepal gray langur) | 322 |
| *Macaca radiata* (Bonnet macaque) | 186 |
| *Macaca fascicularis* (Long-tailed macaque) | 170 |
| *Macaca arctoides* (Stump-tailed macaque) | 133 |
| *Semnopithecus entellus* (Hanuman gray langur) | 126 |
| *Macaca leonina* (Northern pig-tailed macaque) | 103 |
| *Macaca sinica* (Toque macaque) | 80 |
| *Semnopithecus priam* (Tufted gray langur) | 69 |
| *Macaca cyclopis* (Formosan rock macaque) | 66 |
| *Semnopithecus hector* (Tarai gray langur) | 61 |
| *Macaca thibetana* (Tibetan macaque) | 25 |
| *Macaca fuscata* (Japanese macaque) | 20 |
| Unspecified (*MacaquePose* / *OpenImages* / legacy / camera traps) | 1,755 |

## Data Quality & Isolation Guarantees

1. **Split isolation:** Connected components by contributor, observation group, video sequence, and temple/camera site are locked to a single split (`0` cross-split leaks).
2. **Holdout cleanliness:** `valid` and `test` contain `0` draft annotations and `0` noncommercial records.
3. **Deduplication:** All `7,340` images pass exact `SHA-256` and normal/mirrored 64-bit `dHash` near-duplicate checks (`Hamming distance > 4` between any pair).
4. **Box validity:** All YOLO labels use single class `0` (`monkey`), clamped normalized coordinates `(cx, cy, w, h) in [0, 1]`, and pairwise `IoU <= 0.85` per image.
5. **Nighttime & small-scale coverage:** Includes monochrome/IR camera-trap captures and `486` bounding boxes covering under `1%` of frame area; default training uses `imgsz=960` in `configs/train.yaml` to retain distant silhouettes.

## Source Attribution & Licensing

Full per-image provenance and license fields are recorded in `data/manifest.jsonl` and summarized in `data/NOTICE.txt`:

- **Commercially permissive sources:** Open Images V5 (`CC BY 2.0` / `CC BY 4.0`), MacaquePose (`CC BY 2.0` / `CC BY 4.0`), WCS & Saola Working Group Camera Traps (`CDLA-Permissive-1.0`), AgriField-40K (`CC BY-SA 4.0`), open-licensed iNaturalist/Wikimedia observations (`CC0` / `CC BY` / `CC BY-SA`), and Intruder Detection (`ODbL`).
- **Noncommercial research records (`613` images, `train` split only):** PriMAT Assamese macaque frames (`CC BY-NC-SA 4.0`) and `CC BY-NC` / `CC BY-NC-SA` regional wildlife sightings. Pass `--exclude-noncommercial` to `scripts/train.py` if commercial redistribution is required.
