# Dataset Specification

The local dataset in `data/` provides **6,923** single-class (`0: monkey`) image-label pairs across standard `train`, `valid`, and `test` splits (**7,170** bounding boxes). All squashed `legacy` frames have been purged, and all labels are visually audited (`0` draft labels).

## Split Breakdown

| Split | Images | Monkey Positives | Backgrounds | Bounding Boxes | Boxes `<1%` Area | Draft Labels | Noncommercial (`NC`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 5,006 | 4,005 | 1,001 | 6,372 | 639 | 0 | 613 |
| `valid` | 553 | 267 | 286 | 477 | 49 | 0 | 0 |
| `test` | 1,364 | 233 | 1,131 | 321 | 102 | 0 | 0 |
| **Total** | **6,923** | **4,505** | **2,418** | **7,170** | **790** | **0** | **613** |

### Training Split Composition (`80 : 15 : 5`)

The `5,006` training images follow an **80% monkey / 15% hard negative / 5% easy negative** distribution:

- **Monkey positives (`4,005` images, 80.00%):** Regional crop-raiding species, curated urban/rooftop/utility-wire/building scenes, nighttime/IR frames, camera traps, and Asian congeneric macaque and langur observations.
- **Hard negatives (`751` images, 15.00%):** Confounding mammals, birds/squirrels on overhead wires, stray dogs (`184`), cats (`145`), goats (`36`), rooftop/person crowds (`52`), night street scenes (`83`), and WCS camera-trap blanks (`91`).
- **Easy negatives (`250` images, 4.99%):** Empty Pokhara/South Asian overhead utility wires (`99`), agricultural crop plots (`114`), terrace/stone walls (`23`), and building porches (`14`).

An optional commercial-only filtered view preserves `80:15:5` automatically:

```powershell
python scripts/train.py --exclude-noncommercial --dry-run
```

## Species Coverage

Primary conflict species in Pokhara and Kaski District are represented alongside related South and East Asian macaques and gray langurs (**4,505** positive images total):

| Group / Species | Positive Images |
|---|---:|
| *Macaca mulatta* (Rhesus macaque) | 935 |
| *Macaca nemestrina* (Southern pig-tailed macaque) | 604 |
| *Semnopithecus schistaceus* (Nepal gray langur) | 358 |
| *Macaca assamensis* (Assamese macaque) | 356 |
| *Macaca radiata* (Bonnet macaque, incl. subspecies) | 282 |
| *Semnopithecus entellus* (Hanuman gray langur) | 187 |
| *Macaca fascicularis* (Long-tailed macaque) | 178 |
| *Macaca arctoides* (Stump-tailed macaque) | 133 |
| *Macaca leonina* (Northern pig-tailed macaque) | 103 |
| *Macaca sinica* (Toque macaque) | 80 |
| *Semnopithecus priam* (Tufted gray langur) | 69 |
| *Macaca cyclopis* (Formosan rock macaque) | 66 |
| *Semnopithecus hector* (Tarai gray langur) | 61 |
| *Macaca thibetana* (Tibetan macaque) | 25 |
| *Macaca fuscata* (Japanese macaque) | 20 |
| Unspecified (*MacaquePose* / *OpenImages* / *WCS* / *Intruder* / *small*) | 1,048 |

## Data Quality & Isolation Guarantees

1. **Split isolation:** Connected components by contributor, observation group, video sequence, and temple/camera site are locked to a single split (`0` cross-split leaks).
2. **Audit & legacy removal:** `0` draft annotations and `0` squashed `legacy` frames across `train`, `valid`, and `test`.
3. **Deduplication:** All `6,923` images pass exact `SHA-256` and normal/mirrored 64-bit `dHash` near-duplicate checks (`Hamming distance >= 5` across `valid` and `test` vs. `train`, `0` leaks).
4. **Box validity:** All YOLO labels use single class `0` (`monkey`), clamped normalized coordinates `(cx, cy, w, h) in [0, 1]`, `0` degenerate `<4 px @ 960` boxes, and pairwise `IoU <= 0.85` (`max IoU = 0.7006`).
5. **Small-target & low-light coverage:** Includes `112` dark (`luma < 55`) and `30` monochrome/IR monkey positives plus `790` boxes under `1%` of frame area; training uses `imgsz=960` in `configs/train.yaml` so `<32 px` boxes drop from `241` (`640 px`) to `69` (`960 px`).

## Source Attribution & Licensing

Full per-image provenance and license fields are recorded in `data/manifest.jsonl` and summarized in `data/NOTICE.txt`:

- **Commercially permissive sources:** Open Images V5 (`CC BY 2.0` / `CC BY 4.0`), MacaquePose (`CC BY 2.0` / `CC BY 4.0`), WCS & Saola Working Group Camera Traps (`CDLA-Permissive-1.0`), AgriField-40K (`CC BY-SA 4.0`), open-licensed iNaturalist/Wikimedia/Openverse observations (`CC0` / `CC BY` / `CC BY-SA` / `PDM`), and Intruder Detection (`ODbL`).
- **Noncommercial research records (`613` images, `train` split only):** PriMAT Assamese macaque frames (`CC BY-NC-SA 4.0`) and `CC BY-NC` / `CC BY-NC-SA` regional wildlife sightings. Pass `--exclude-noncommercial` to `scripts/train.py` if commercial redistribution is required.
