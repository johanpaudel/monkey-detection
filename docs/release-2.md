# Pokhara monkey detection dataset · release 2

13 December 2026

The active dataset lives in `data/unified/`. Open `data.yaml` for the standard YOLO splits and `manifest.jsonl` for all image records. One class, `0 monkey`, covers macaques and langurs. Species tags support auditing. [Aggregate data](eda-release-2.json) is safe to inspect without downloading the images.

## What changed

Open `data/unified/review.html` in a desktop browser to filter the private collection by split, source, species and scene. Select a photograph to inspect the labels and attribution. Gold boxes are drafts. Green boxes come from the source annotations or their conversion. The gallery uses adjacent files, works offline and can be regenerated with `python scripts/review_page.py`.

From [release 1](unified-dataset.md), 3,852 images remain after setting aside 743 flagged training positives. The combined set adds 333 wildlife camera-trap images, 176 observation photos and 105 sampled video frames. The last screening step removed 30 camera-trap images and 50 video frames with strong similarity to retained examples. The original images and exclusions are preserved locally.

| Split | Images | With monkeys | Candidate backgrounds | Boxes | Boxes under 1% of frame | Images with draft boxes |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2,275 | 1,620 | 655 | 2,269 | 123 | 73 |
| Validation | 742 | 629 | 113 | 721 | 20 | 12 |
| Test | 1,307 | 264 | 1,043 | 372 | 95 | 56 |
| **Default configuration** | **4,324** | **2,513** | **1,811** | **3,362** | **238** | **141** |
| Research only | 142 | 142 | 0 | 338 | 42 | 37 |
| **All records** | **4,466** | **2,655** | **1,811** | **3,700** | **280** | **178** |

Small targets now contribute 20 validation boxes and 95 test boxes, up from zero and one respectively. The screened training list rose from 78 to 123 small boxes. Only 15 training boxes cover less than 0.25% of the frame. Pixel area is a proxy for apparent size and cannot establish distance in metres. Training includes 347 real agricultural backgrounds. The 1,043 test backgrounds also include people, cats, dogs and wildlife. No background has been independently certified empty of monkeys.

## Species coverage

Counts are positive images tagged by the source. Neither individual animals nor independent sightings can be counted reliably from these photographs.

| Source identification | Train | Validation | Test | Research |
|---|---:|---:|---:|---:|
| Rhesus macaque | 625 | 603 | 26 | 12 |
| Assamese macaque | 26 | 4 | 15 | 126 |
| Himalayan gray langur | 22 | 5 | 23 | 4 |
| Other macaques and langurs | 96 | 17 | 55 | 0 |
| Unspecified | 851 | 0 | 145 | 0 |

**The training set is still heavily biased toward zoo rhesus.** Of 673 training images tagged with one of the three target species, 92.9% are rhesus. A single zoo contributes 600. After removing those zoo photos from this calculation, the counts are 25 rhesus, 26 Assamese and 22 Himalayan gray langur. The 851 unspecified positives account for 52.5% of all training positives. Another zoo supplies 600 of 629 validation positives.

The [local observation review](species-review.md) found 23 rhesus, six Assamese and two langur records around Pokhara. These 31 opportunistic reports have uneven observation effort, multiple years and obscured locations. A population ratio cannot be inferred from these reports. Retain rare species and measure performance by species and site. Estimate actual exposure from independently recorded visits per camera-hour in Pokhara before setting any sampling weights.

## Evidence for the requested conditions

| Condition | Available evidence | Gap |
|---|---|---|
| Local cameras | 17 submitted photos in the wider Pokhara search area, with 15 restricted to research. Another 91 photos came from Nepal records. | No verified public municipal CCTV sequence with monkeys, camera-hours or confirmed city boundaries for every observation. |
| Crop fields | 347 agricultural backgrounds and six draft positives from four field or farm observations. Three of the six are research only. | A field description does not establish a crop-entry event. A Nepal photo of a camera display was excluded. |
| Low light | 155 candidate night wildlife distractors, plus four dark or flash-lit examples of other macaques. | No verified night video of the local target species. Timestamps can be wrong. Day-to-night augmentation would not close this gap. |
| Distant animals | 238 small boxes in the default configuration. Other macaques in forest camera traps contribute many of them. | The dataset does not establish performance at a particular camera height, zoom or distance. |
| Motion | 105 retained Assamese macaque frames sampled from 12 videos in Thailand. | These frames are correlated, restricted to research and unsuitable for estimating false alerts per camera-day. |

[WCS Camera Traps](https://lila.science/datasets/wcscameratraps) supplied forest imagery from Laos and Indonesia under [CDLA Permissive 1.0](https://cdla.dev/permissive-1-0/). The retained frames span 265 location IDs, with 159 in training, 31 in validation and 75 in test. Among the 12 retained WCS target-species frames from Laos, ten are Assamese and two are rhesus. Other macaques contribute scale and lighting examples. Source boxes were converted to YOLO. The larger class index also identified six Assamese candidates outside the box index. Two were manually located before similarity screening.

[GBIF Nepal](https://www.gbif.org/occurrence/search?country=NP&media_type=StillImage) and [iNaturalist](https://www.inaturalist.org/) supplied 176 photos across 174 observation IDs, including 62 range-wide examples and six farm photos. The farm records describe [a crop field](https://www.inaturalist.org/observations/305957932), [farmland](https://www.inaturalist.org/observations/318468248), [an abandoned farm](https://www.inaturalist.org/observations/135332838) and [a farm in Gujarat](https://www.inaturalist.org/observations/414920750). Photo-specific terms and credits are in the manifest. Community species tags can be wrong.

[PriMAT](https://doi.org/10.25625/CMQY0Q) by Richard Vogg is used under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347669). Only the verified evaluation archive, file 128223, contributed frames. Sampling started at one frame per second before similarity screening. The second archive, file 128222, timed out and contributed nothing. Research files are deliberately outside the YAML. The inherited sources retain their [original terms and unresolved permissions](unified-dataset.md#inputs-and-rights). Keep the collection private pending rights review.

## Integrity and limitations

- The build keeps each WCS location and sequence, observation ID, matching contributor credit and PriMAT clip within one partition. Matching credit names may combine people or miss aliases. Camera independence is unknown for web imagery. The prior holdouts take precedence, with noncommercial records restricted to research. A stable hash selects approximately one fifth of the remaining new contributor and site groups for validation.
- Recomputed SHA-256 and 64-bit grayscale difference hashes on the actual JPEGs. The filter keeps the first match by partition and ID order and excludes later matches within four bits, including reflected versions. Similar backgrounds can cause false matches and significant visual changes can hide related frames.
- Verification decodes each exported image, recomputes hashes, checks the file inventory, class and normalized box bounds, compares labels with the manifest, checks partition isolation and recomputes aggregate counts. These tests cannot verify species, missing animals or box accuracy.
- The 178 draft images use review-grid rectangles. A second annotator should inspect every draft at full resolution and check the remaining 851 unspecified training positives. The evaluation subset has 68 draft images across validation and test. Do not treat validation or test scores as municipal acceptance evidence. See the [field protocol](pokhara-methodology.md).

## Local verification and rebuild

Run from the project root with Python 3.12 and NumPy 2, Pillow, PyAV and ijson. The source images and local credits stay outside Git.

```sh
python scripts/unify.py verify
python -m unittest discover -s tests -v
```

For a rebuild, preserve the same local source snapshots. Follow the [base build](unified-dataset.md#rebuild-locally) if the archived release is missing. Retain the private observation credits and manual rectangles. Live queries change over time, so downloads alone cannot guarantee an exact rebuild. The collection order when refreshing sources is below. Recheck candidate IDs and all manual labels if any source changes.

```sh
python scripts/nepal_photos.py
python scripts/farm_photos.py
python scripts/camera_review.py
python scripts/review_sets.py
python scripts/conservation.py audit
python scripts/conservation.py
python scripts/nepal_extension.py
python scripts/unify.py build --stage
```

The staged build goes to `data/cache/release2/`, refuses to overwrite an existing folder and runs verification automatically. The optional `scripts/primat_test.py` downloader is for a future research refresh. If a verified second archive is extracted, the next build will include its labeled samples in research and counts will change.
