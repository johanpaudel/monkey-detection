# Pokhara monkey detection dataset · release 3

13 December 2026

The active dataset lives in `data/unified/` (`data/unified/data.yaml` for YOLO training/evaluation; `data/unified/manifest.jsonl` for full per-image provenance). One detection class, `0 monkey`, covers macaques and langurs, while species tags preserve Pokhara/Kaski crop-raiding representation and support per-species auditing. [Aggregate statistics](eda-release-3.json) contain counts without private URLs or credits.

---

## 1. Audit of Previously Collected Sources (Release 2 Snapshot)

Before adding new datasets, the existing collection (archived intact at `data/raw/release-2/`) was audited:

| Aspect | Release 2 State | Gap Identified |
|---|---|---|
| Total unified pairs | 4,466 (2,275 train, 742 valid, 1,307 test, 142 research) | Single-zoo bias and broken local species ratio |
| Tagged crop-raiding species (`default`) | 1,254 *M. mulatta* (92.8%), 45 *M. assamensis* (3.3%), 52 *Semnopithecus* (3.8%) | **95.7% (`1,200`)** of tagged *M. mulatta* came from two Japanese zoos (`ZooC`, `ZooD`), while Assamese macaques and langurs were severely underrepresented |
| Small targets (<1% area) | 238 in `default` (123 train, 20 valid, 95 test) | Needed more multi-animal outdoor street/temple/urban scenes |
| Verified monkey-free backgrounds | 1,811 candidate backgrounds, 0 independently human-certified monkey-free | Needed Pokhara livestock/urban/crop distractors (`goat`, `cattle`, `dog`, `bird`, `house`, `porch`, maize/wheat fields) |
| Local hash consistency | 1-bit Pillow version discrepancy on `ZooD_8ac769040f9dd3d8` | Clean rebuild under local Pillow 11.2.1 resolved verification mismatch |

---

## 2. Five Newly Downloaded & Visually Reviewed Internet Supplements

All new downloads were fetched reproducibly via `scripts/fetch_expansion.py` into `data/raw/expansion/`, auto-boxed where unboxed using `YOLOWorld` (`scripts/review_expansion.py`), rendered to contact sheets (`data/cache/expansion_sheets/`), and visually reviewed before integration (`scripts/expansion_decisions.json`):

1. **Google Open Images V5 (`openimages` — `CC BY 2.0` photos, `CC BY 4.0` human boxes):**
   - Downloaded **167** `/m/08pbxl` positive candidates and **428** negative candidates across `validation` and `test` (excluding any IDs in `intruder` or `kyoto` and checking `Rotation == 0` / EXIF orientation == 1).
   - **Critical visual review findings:**
     - Open Images `/m/08pbxl` ("Monkey") mixes non-target taxa (apes, sloths, fruit bats, tarsiers, lemurs, tamarins, baboons, New World monkeys). Only **20** visually confirmed macaque and South Asian langur images were kept (`7` *Macaca mulatta*, `4` *Semnopithecus entellus*, `9` `unspecified` macaques).
     - Open Images human `Confidence == "0"` on `/m/08pbxl` (`certified_no_monkey_scene`) frequently contained lemurs, apes, sloths, and even a silvered leaf monkey. All `certified_no_monkey_scene` items were discarded; only the **190** explicitly boxed non-primate `distractor_*` images (goats, sheep, cattle, dogs, birds, porches, houses, buildings) were inspected across 12 contact sheets, keeping **187** verified monkey-free hard negatives.
2. **Kyoto `MacaquePose v1` Open Images In-The-Wild Subset (`kyoto_oid` — `CC BY 2.0` photos, `CC BY 4.0` instance masks):**
   - Downloaded **170** unused outdoor/multi-macaque images via CRC-checked byte-ranges from `macaquepose_v1.zip`, prioritizing Nepal/Kathmandu/Swayambhunath/India/roof/street/temple metadata hits (`54` keyword hits tagged *Macaca mulatta*, remainder `unspecified`).
   - Visual review excluded **33** images with snow/onsen Japanese macaques, watermarks, white borders, or extreme macro crops, keeping **137** multi-animal outdoor scenes (`387` boxes, `110` multi-monkey images).
3. **Open-Licensed Field Observations (`field_obs` — `CC0`, `CC BY`, `CC BY-SA` from iNaturalist, GBIF & Wikimedia Commons):**
   - Downloaded **304** non-captive, non-NC images (`103` *Macaca assamensis*, `93` *Semnopithecus schistaceus / hector / entellus*, `108` wild/urban/Himalayan *Macaca mulatta*).
   - `YOLOWorld` (`yolov8s-worldv2.pt`) pass 1 + pass 2 (`["monkey", "macaque", "langur"]`) boxed **196** images (`field_obs/auto_boxes.json`). Visual review of 14 gridded contact sheets excluded **29** items (illustrations, taxidermy mount, extreme face crops, or incomplete boxes on multi-monkey shots), retaining **167** clean field images (`65` *M. assamensis*, `53` *Semnopithecus* spp., `49` *M. mulatta*).
4. **LILA BC WCS Camera Traps (`wcs_more` — `CDLA-Permissive-1.0`):**
   - Downloaded **80** location-disjoint Asian daytime wildlife distractors (`bos`, `bubalus`, `canis`, `gallus`, `sus`, `muntiacus`, `felis`) from locations outside `test` and `valid` holdouts (**76** retained after dedup).
5. **HuggingFace `AgriField-40K` (`agrifield_more` — `CC BY-SA 4.0`):**
   - Downloaded **170** additional well-exposed crop-field background views across wheat, maize, soil, and mixed plots (sampled contact sheets verified monkey-free).

---

## 3. Release 3 Split Summary & Crop-Raiding Species Proportions

Following Pokhara/Kaski field conflict evidence ([species-review.md](species-review.md): `23` rhesus : `6` Assamese : `2` langur = `74.2% : 19.4% : 6.5%`; Kaski mid-hill crop-raiding literature identifying *Macaca mulatta* as ~74% of primate raids), `scripts/unify.py` deduplicates across all 5,307 candidates (removing `96` SHA-256 / `dHash <= 4` duplicates) and calibrates `train` and `valid` via `balance_species()` by retaining **100% of verified wild/urban *M. assamensis* and non-zoo *M. mulatta*** while downsampling single-zoo `ZooC`/`ZooD` and excess langur contributor buckets. `test` (rare-species-stratified evaluation) and `research` (noncommercial holdout) remain untouched.

### Split Counts (Release 3)

| Split | Images | With monkeys | Backgrounds | Boxes | Boxes <1% area | Multi-animal | Draft boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 2,444 | 1,394 | 1,050 | 2,233 | 124 | 391 | 168 |
| `valid` | 260 | 109 | 151 | 240 | 21 | 71 | 25 |
| `test` | 1,312 | 269 | 1,043 | 377 | 95 | 65 | 61 |
| **Default (`data.yaml`)** | **4,016** | **1,772** | **2,244** | **2,850** | **240** | **527** | **254** |
| `research` (noncommercial) | 142 | 142 | 0 | 338 | 42 | 94 | 37 |
| **All records** | **4,158** | **1,914** | **2,244** | **3,188** | **282** | **621** | **291** |

### Crop-Raiding Species Proportions (Pokhara / Nepal Target: `74.2% : 19.4% : 6.5%`)

| Partition | *Macaca mulatta* (Rhesus) | *Macaca assamensis* (Assamese) | *Semnopithecus* spp. (Langur) | Total | Share (% Rhesus / % Assamese / % Langur) |
|---|---:|---:|---:|---:|---|
| `train` | 284 | 74 | 25 | 383 | **74.15% / 19.32% / 6.53%** |
| `valid` | 50 | 13 | 4 | 67 | **74.63% / 19.40% / 5.97%** |
| `train + valid` | 334 | 87 | 29 | 450 | **74.22% / 19.33% / 6.44%** |
| `test` (rare-species holdout) | 26 | 15 | 30 | 71 | 36.62% / 21.13% / 42.25% |
| `default` (`train + valid + test`) | 360 | 102 | 59 | 521 | 69.10% / 19.58% / 11.32% |

- Single-zoo dependence among tagged *M. mulatta* in `default` fell from **95.7%** (`1,200 / 1,254`) in Release 2 to **54.4%** (`196 / 360`) in Release 3, while non-zoo wild/urban/Nepal/OpenImages/KyotoOID *M. mulatta* tripled from **54** to **164**.
- Tagged *M. assamensis* in `default` more than doubled from **45** to **102** (`228` total including `research`).

---

## 4. Verification & Rebuild

```sh
python scripts/fetch_expansion.py
python scripts/review_expansion.py
python scripts/review_expansion.py --rescue
python scripts/unify.py build
python scripts/unify.py verify
```

Inspect `data/unified/review.html` in a desktop browser to audit draft boxes (`291` total draft images) before production training. As emphasized in [field-testing.md](field-testing.md) and [pokhara-methodology.md](pokhara-methodology.md), public internet and camera-trap datasets do not replace site-matched Pokhara municipal CCTV footage and timed monkey-free camera hours.
