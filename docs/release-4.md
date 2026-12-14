# Pokhara monkey detection · release 4

14 December 2026 · Private development dataset

Open the [unified gallery](../data/unified/review.html) and choose **Coverage → Monkeys only** to hide the background images. **New in release 4** shows the 815 additions. Use [the source gallery](../data/raw/field_collection/catalog.html) to open the saved JPEGs and follow the photographer credits, including photos excluded from the detector dataset. Both galleries work locally. Only [aggregate counts](eda-release-4.json) are included in the project documentation.

## What changed

The active dataset is `data/unified/`. Its single YOLO class is `0 monkey`. The [default configuration](../data/unified/data.yaml) uses 4,360 images. Research images share the manifest and remain outside the configuration.

| Partition | Total | With monkeys | Backgrounds | Boxes | Images with draft labels | Added |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2,770 | 1,720 | 1,050 | 2,639 | 494 | 326 |
| Validation | 268 | 117 | 151 | 248 | 33 | 8 |
| Test | 1,322 | 279 | 1,043 | 391 | 71 | 10 |
| Research | 613 | 613 | 0 | 1,043 | 402 | 471 |
| Total | 4,973 | 2,729 | 2,244 | 4,321 | 1,000 | 815 |

All 4,158 release 3 IDs, image digests, boxes and split assignments were preserved. The previous snapshot is in `data/raw/release-3/`. The 815 additions contributed 1,133 boxes. No new photo became a background. Legacy backgrounds include crops, animals and people intended to expose false alerts. Check them for missed monkeys before relying on a false-positive estimate.

## New images and evidence

Open an individual saved JPEG directly below. The full gallery draws the provisional boxes over these same files.

| Example | Saved JPEG | Source |
|---|---|---|
| Four macaques in a field | [Test photo](../data/unified/test/images/field4_448120042.jpg) | [iNaturalist](https://www.inaturalist.org/observations/250548147) |
| Monkey at night in Kathmandu | [Training photo](../data/unified/train/images/field4_commons_165155430.jpg) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Guardian_of_Swayambhunath.jpg) |
| Nepal forest camera, langur | [Research photo](../data/unified/research/images/field4_429667047.jpg) | [iNaturalist](https://www.inaturalist.org/observations/241109045) |
| Nepal forest camera, dark monochrome image | [Research photo](../data/unified/research/images/field4_430000607.jpg) | [iNaturalist](https://www.inaturalist.org/observations/241283171) |

The 25 Pokhara-vicinity images have source tags for 16 rhesus macaque, six Assamese macaque and three Himalayan langur photos. Several observations include more than one photo. These counts cannot determine the number of individual monkeys.

- **1,025 source photos** were downloaded and screened, including 711 iNaturalist photos and 314 Wikimedia Commons photos. The source gallery links each file to its record. The active dataset includes 513 new iNaturalist photos and 188 new Wikimedia photos. Another 324 photos remain available for inspection, including six similar images removed during the final comparison. The remaining 19 Wikimedia search results had no successful image download.
- **Eight previously unboxed photos** from the Pokhara vicinity now have provisional boxes. The complete release has 25 Pokhara-vicinity images across 19 observation groups, with three in test and 22 in research. A separate wider search contributed 32 images. Its rectangle extends beyond Kaski and cannot establish a municipal location. Three more originals from [Pokhara](https://www.gbif.org/occurrence/4883255024), [Begnas](https://www.gbif.org/occurrence/5018031788) and the [surrounding area](https://www.gbif.org/occurrence/5024125245) are inspection-only in `data/review/pokhara/` due to their terms.
- **41 camera-trap photos** from Nepal show monkeys in a forest setting, including [langurs](https://www.inaturalist.org/observations/241109045) and [macaques](https://www.inaturalist.org/observations/241110936). These records share a contributor and are all in research. They cannot establish camera-level generalization.
- **174 Kathmandu temple images** came from [Swayambhunath](https://commons.wikimedia.org/wiki/Category:Macaca_mulatta_in_Swayambhunath) and [Pashupatinath](https://commons.wikimedia.org/wiki/Category:Macaca_mulatta_in_Pashupatinath). These are independent public photos. They do not reproduce any Nepal research team's private dataset.
- **106 annotated video frames** survived sampling and similarity checks across all 12 newly downloaded [PriMAT test videos](https://doi.org/10.25625/CMQY0Q). Richard Vogg's [PriMAT research](https://pmc.ncbi.nlm.nih.gov/articles/PMC13132186/) provides wild Assamese macaque tracking footage in Thailand. These files remain in research under CC BY-NC-SA 4.0. The original test archive is `data/raw/conservation/primat-test.tar`. The extracted directory `data/raw/conservation/primat/` contains 301 labeled samples at up to two frames per second. Sampling once per second yielded 153 candidates and similarity filtering removed 47. Including earlier material there are 211 retained frames from 24 clips.
- **Six night photos** showed visible monkeys, including [one in Kathmandu](https://commons.wikimedia.org/wiki/File:Guardian_of_Swayambhunath.jpg). Five additional photos are tagged as low light. One [regional field image](https://www.inaturalist.org/observations/250548147) has four macaques in a ploughed field. Context counts overlap with the source counts above. A single image cannot establish a crop entry, damage or detection latency.
- **87 new small boxes** cover less than 1% of their image, across 59 added images. The complete release contains 369 such boxes, including 48 below 0.25%. Box area is a proxy for apparent size. Distance in metres is unknown.

## Quality and coverage limits

Contact-sheet screening yielded 707 photo candidates from the new downloads. After filtering and the local recheck there are 709 new draft photographs, of which 427 use screened YOLOWorld proposals and 282 use manually placed rectangles. Small, overlapping, occluded and edge-of-frame animals need a second full-resolution review. The other 106 additions use the published video labels. Inspect the 33 validation and 71 test draft images first. Neither split is a local field benchmark.

The update retained available examples without enforcing a population quota. For 54 earlier Kyoto records, a search based on location and keywords was insufficient to establish rhesus species. Their metadata now says `unspecified` and retains `previous_species_tag`. Their monkey boxes did not change. Among 716 training and validation images tagged with the three target groups, 583 are rhesus (81.42%), 89 Assamese (12.43%) and 44 langur (6.15%). These are source tags on images. The historical JSON key `crop_raiding_proportions` does not measure crop incidents or estimate Pokhara population shares.

No downloadable, rights-cleared continuous Pokhara municipal CCTV set, local night stream or local crop-entry sequence was verified. [CamTrapAsia](https://zenodo.org/records/10780971) publishes capture tables and supporting analysis. The [Chitwan camera study](https://link.springer.com/article/10.1007/s10344-026-02156-x) makes its data available on request. No private data was requested. A [Nepal alert project](https://ieeexplore.ieee.org/document/10771533/) documents a system, but the public description did not provide an image archive. Synthetic farm scenes and footage of unrelated primates were excluded from this expansion.

Before making a municipal performance claim, use independent time-continuous recordings from the intended cameras. Keep whole sites and date ranges held out. Annotate first appearance, actual boundary crossings, occlusion, lighting and periods with no monkeys. Report event recall, false alerts per camera-day and time to first alert by site, lighting and apparent size. Close-up photos and frames from one clip are not independent events.

## Files, checks and reuse

The source metadata, SHA-256 photo fingerprints, proposals and review decisions live in `data/raw/field_collection/`. The manifest stores source links, credits and terms for the additions. Photos were resized or re-encoded. The research partition is excluded from YAML. Inherited sources still require rights review before deployment or redistribution. Keep the mixed dataset and the source cache private.

The acquisition scripts are `field_collection.py`, `regional_collection.py`, `temple_collection.py`, `after_dark.py` and `site_collection.py` in `scripts/`. Run new searches in a separate working copy so published metadata cannot overwrite saved decisions. Use `scripts/field_review.py --sheets` for the numbered contact sheets. The detector supplied proposals only. No training was performed.

From the repository root, use the original Pillow 11.2.1 and NumPy 2.2.6 environment for matching image fingerprints.

```powershell
py -B scripts/unify.py verify
py -B scripts/review_page.py
py -B scripts/field_gallery.py
```

To reproduce a staged copy from the preserved local inputs, run `py -B scripts/field_release.py`. It reads release 3, source metadata, photos, review decisions and extracted video annotations. It refuses to overwrite a staged folder, writes to `data/cache/field_release/` and leaves the active dataset untouched. The archived and active manifests were checked before and after installation. Exact hashes and mirrored difference hashes within four bits flagged 53 candidates. Validation checks normalized label geometry, designated research terms, file membership, image fingerprints and isolation of recorded observation, contributor and sequence IDs. Missing site IDs and visually similar images outside the hash threshold can still hide overlap.
