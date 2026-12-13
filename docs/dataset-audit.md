# Dataset Quality Audit & Pokhara Metropolitan City Readiness Review

> Historical audit of the raw export. See the [current dataset report](release-2.md) for the cleaned release. Interpret the perceptual matches below as similarity flags. Equal hashes do not prove image identity, and the amount of score inflation is unknown. Local species frequencies and camera distances still need field confirmation.

**Verdict:** **NOT sufficient on its own** for a production Pokhara Metropolitan City municipal monkey detection system. The current dataset (`data/`, sourced from Roboflow `aaa-bpy7y/monkey-8wuhp` v2) should only be used as a **cleaned and deduplicated warm-start pre-training dataset**, never as the sole training set or as an unbiased evaluation benchmark.

---

## 1. Dataset Inventory (Organized under `data/`)

| Split | Images | Labels | Total Boxes | Avg Boxes/Img | Unique Pre-`.rf.` Bases | Disk Size |
|---|---:|---:|---:|---:|---:|---:|
| `data/raw/legacy/train` | 9,732 | 9,732 | 12,612 | 1.30 | 4,866 (2× aug) | 451.3 MB |
| `data/raw/legacy/valid` | 974 | 974 | 1,264 | 1.30 | 974 | 45.9 MB |
| `data/raw/legacy/test` | 243 | 243 | 327 | 1.35 | 243 | 11.2 MB |
| **Total** | **10,949** | **10,949** | **14,203** | **1.30** | — | **508.4 MB** |

- **Format integrity:** `nc: 1` (`0: monkey`), all `.jpg` images, 0 missing image/label pairs, 0 corrupt JPEGs, 0 malformed label lines, 0 out-of-bounds normalized coordinates.

---

## 2. Six Critical Quality & Domain Findings

### 1. Severe Train / Validation / Test Data Leakage (~66%)
- Flip-invariant perceptual hashing (`dHash`) reveals that **123 / 243 (50.6%)** of `test` images and **489 / 974 (50.2%)** of `valid` images are exact visual duplicates of images in `train` (for example, `monkey1005` in `test` and `monkey4527` in `train` are identical frames).
- At Hamming distance $\le 4$ (near-duplicates), overlap with `train` rises to **161 / 243 (66.3%)** of `test` and **639 / 974 (65.6%)** of `valid`.
- Even within unique-base `train` images (before Roboflow's 2× augmentation), **1,325 / 4,866 (27.2%)** are exact `dHash` duplicates of other base images, and **231 / 243** `test` filenames are numerically adjacent ($\pm 1$) to `train` filenames (sequential video frames split across `train`/`valid`/`test`).
- **Impact:** The pilot `0.909` mAP@50 reported in [README.md](../README.md) is heavily inflated by data leakage and does not measure generalization to unseen cameras or sites.

### 2. Zero Background / Hard-Negative Images (0%)
- **0 / 10,949** images have empty label files (`0.00%`).
- Every single image in the dataset contains at least one monkey. In continuous 24/7 municipal CCTV deployment, a model trained without verified monkey-free hard negatives will suffer high false-alarm rates on people, stray dogs, livestock, birds, swaying tree foliage, shadows, and power lines.

### 3. Domain & Species Mismatch for Pokhara Metropolitan City
- **Local Pokhara context:** Human-monkey conflict in Pokhara wards (e.g., Lamachaur / Ward-19, Pumdibhumdi, and urban-forest/agricultural fringes) is overwhelmingly driven by **Rhesus Macaques (*Macaca mulatta*, locally *Rato Badar*)**, with occasional **Assamese Macaques (*M. assamensis*)** and **Hanuman / Gray Langurs (*Semnopithecus* spp.)** moving along rooftops, utility wires, compound walls, streets, and maize/vegetable plots.
- **What is in this dataset:** Visual inspection of random `test` samples revealed:
  - Non-native African species (e.g., spot-nosed guenon in `monkey1005` / `monkey4527`, baboon in `monkey5001`).
  - Stock photos with watermarks (`dreamstime`, `Getty Images`).
  - Taiwanese TV news broadcast screenshots with lower-third graphics and subtitles (`monkey2303`).
  - Extreme macro fur close-ups (`monkey5677`) that cannot occur on fixed municipal CCTV.

### 4. Close-Up Scale Bias vs. Elevated CCTV Small Objects
- In `train`, median bounding-box area is **17.0%** of the frame (`p25 = 5.9%`, `p75 = 34.3%`), and **14.0%** of boxes are huge (`> 50%` of frame area).
- Only **6.4%** of `train` boxes are small (`< 1%` frame area) and **1.1%** are tiny (`< 0.25%` frame area).
- Real street/rooftop/perimeter CCTV cameras mounted at height typically observe monkeys at 10–40 m, where a monkey spans roughly `0.1%–2%` of the frame. A model biased toward close-up portraits misses distant monkeys and triggers false positives on distant textures.

### 5. Aspect-Ratio Stretching, Low-Res Thumbnails & Pre-Baked Rotations
- Every image is forced into one of only two square resolutions: **`640x640` (9,686; 88.5%)** or blurry **`224x224` (1,263; 11.5% — including 30 in `test` and 115 in `valid`)**, squashing rectangular scenes into 1:1 squares rather than preserving aspect ratio.
- **50 / 243 (20.6%)** of `test` and **160 / 974 (16.4%)** of `valid` contain black rotation-border corners (e.g., `monkey251` rotated sideways), meaning pre-baked geometric augmentations leaked into the evaluation splits.

### 6. Noisy / Incomplete Bounding Boxes
- Spot checks found truncated boxes (`monkey712`, `monkey5001`), unannotated partial monkeys (`monkey251`), and ambiguous partial-body boxes on close-up fur shots (`monkey5677`).

---

## 3. Roadmap to Pokhara Production Quality

1. **Phase 1 — Clean & Deduplicate Baseline**
   - Group all images by perceptual hash (`dHash`) so near-duplicates never cross splits; drop `224x224` thumbnails, watermarked/news screenshots, pre-rotated border artifacts, and non-macaque species. Re-split strictly at the image-cluster level for an honest baseline.
2. **Phase 2 — Collect Pokhara Ward CCTV Footage**
   - Record real target-camera clips across Pokhara sites (rooftops, electric lines, compound walls, streets, crop edges) covering **Rhesus macaques** (and langurs if present) at **5 m, 15 m, 25 m, and 40 m**, both lone animals and troops, across bright sun, monsoon rain, valley fog, dawn/dusk, and IR night vision.
   - Enforce **session/site/date-level splitting** (reserve entire sites or dates for `valid` and `test`; never split sequential frames from the same clip across splits).
3. **Phase 3 — False-Positive Suppression (Hard Negatives & Distractors)**
   - Add **5–10%** verified monkey-free hard-negative frames from the same Pokhara cameras (empty `.txt` label files) covering pedestrians, stray dogs, goats/cattle, crows/pigeons, wind-blown branches, and shadows.
   - Run iterative **hard-negative mining**: run the detector over monkey-free Pokhara footage, collect high-confidence false positives, and add them as empty-label training frames. Optionally label explicit distractor classes (`person`, `dog`, `livestock`, `bird`) to reduce confusion.
4. **Phase 4 — Model & Deployment Engineering**
   - Train/infer at higher resolution (e.g., `imgsz=1280`) or add a P2 small-object detection head / SAHI tiling for wide-angle perimeter cameras.
   - Apply **temporal confirmation** via multi-object tracking (`ByteTrack` / `BoT-SORT` — alert only when a track persists across $N$ consecutive frames) and static **ROI masking** (exclude distant swaying foliage or busy public roads).
   - Validate against municipal KPIs in [field-testing.md](field-testing.md) — **recall by distance band**, **precision**, **false alerts per camera-day**, and **alert latency** — before enabling resident-facing notifications.
