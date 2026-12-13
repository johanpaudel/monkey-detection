# Pokhara species and camera-data review

13 December 2026 · Dataset work only

This audit covers the original development release and its screening inputs. See [release 2](release-2.md) for the integrated dataset and new counts. No current municipal population estimate was verified.

## Species evidence

A [historical primate census](https://www.researchgate.net/publication/286695553_Primate_census_in_different_parts_of_Nepal) recorded 125 rhesus macaques in March 1996 near the former Manipal Medical College site in Pokhara. [Sharma and Acharya](https://www.nepjol.info/index.php/BANKO/article/view/21222) also documented rhesus conflict in Pumdivumdi/Tallokodi. Neither gives the current population proportions of all three species across the city.

I checked [iNaturalist primate observations in the surrounding area](https://www.inaturalist.org/observations?taxon_id=43367&quality_grade=research&nelat=28.36&nelng=84.15&swlat=28.05&swlng=83.82) using a rectangle extending beyond the city boundary. After restricting to research-grade, non-captive photo observations of the three target taxa, 31 records remained from 24 observers. The search covers records from different years and does not measure observation effort.

| Species | Regional records | Record share | One record per observer, species and day | Confirmed source in original training positives |
|---|---:|---:|---:|---:|
| Rhesus macaque | 23 | 74.2% | 21 | 600 |
| Assamese macaque | 6 | 19.4% | 5 | 0 |
| Himalayan gray langur | 2 | 6.5% | 2 | 0 |
| Unspecified primate | — | — | — | 1,594 |

All six Assamese localities were obscured. The two langur observations refer to the wider area. The percentages above describe submitted records only. Do not use them as census percentages or sampling weights. Multiple observations may reflect a single troop. The operational denominator should be independent visible visits per monitored camera-hour for each setting, with troop counts reported separately.

Of the 2,194 original positive training photos, 600 (27.3%) have source-confirmed rhesus identity from a single zoo. The remaining 1,594 (72.7%) lack dependable species metadata. All 600 validation positives come from another rhesus zoo. None of the 145 test positives have verified species metadata. The absence of an explicit tag cannot establish absence of an animal. The development set cannot estimate recall for each local species.

## Second quality pass

I visually screened contact sheets of all 1,594 unspecified training positives and isolated 743 candidates for further review, including rotated scenes, highly similar indoor sequences, broadcast overlays, unrelated primates and ambiguous views. This is a conservative visual filter. It may exclude valid animals, and retained images still need full-resolution taxonomic and box review. Rechecked flagged small-target examples separately. Nothing was deleted from the original release.

| Training input | Images | Positives | Background candidates | Boxes | Below 1% of frame |
|---|---:|---:|---:|---:|---:|
| `data/raw/release-1/data.yaml` | 2,766 | 2,194 | 572 | 3,018 | 148 (4.9%) |
| `data/raw/release-1/reviewed.yaml` | 2,023 | 1,451 | 572 | 2,054 | 78 (3.8%) |

The stricter list has 600 known rhesus images and 851 unspecified positives. It sacrifices 70 small boxes, so keep the full release for comparison. The list does not alter validation or test data. Review IDs live in `scripts/review_flags.txt`.

## Newly acquired sources

| Source | Local inventory | Limits |
|---|---|---|
| [iNaturalist regional search](https://www.inaturalist.org/observations?taxon_id=43367&quality_grade=research&nelat=28.36&nelng=84.15&swlat=28.05&swlng=83.82) and [GBIF Nepal](https://www.gbif.org/occurrence/search?country=NP&media_type=StillImage) | 64 photos covering 34 rhesus, six Assamese and 24 Himalayan langur photos. 27 regional images and 37 additional Nepal images. | Community observations. Each photo has its own attribution and use terms. Multiple pictures can represent one observation. |
| [WCS Camera Traps](https://lila.science/datasets/wcscameratraps) | 169 stills from Laos and Indonesia with source boxes and sequence metadata. Includes 18 photos tagged with the target macaque species. | CDLA Permissive. The rest include other macaque species and distractors. Foreign forest views differ from Pokhara. Some nighttime timestamps conflict with visible daylight. |
| Farm and field observations | Eight images from five observations. See links below. | Individual photos cannot establish a field-entry event. Some have overlays or near-identical poses. |

I checked observations explicitly mentioning [a rhesus in a crop field in India](https://www.inaturalist.org/observations/305957932), [Uttarakhand farmland](https://www.inaturalist.org/observations/318468248), [a field in Nepal](https://www.inaturalist.org/observations/410064211), [an abandoned farm in Sikkim](https://www.inaturalist.org/observations/135332838) and [a farm in Gujarat](https://www.inaturalist.org/observations/414920750). Field context is observer-reported. The Gujarat langurs are a different species. Neither these stills nor the original 347 agricultural backgrounds demonstrate detection of a monkey crossing into crops.

I also checked Nepal field studies, Kaggle, Roboflow, LILA, Hugging Face, GitHub, Mendeley, Dryad, Zenodo and GBIF. I did not verify a public Pokhara municipal monkey CCTV dataset, continuous crop-entry sequences, or local night footage with the target species. A [central Nepal study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13006775/) reports crop foraging, but its open supplements are a figure and table. The [Nepal monitoring project](https://ieeexplore.ieee.org/document/10771533/) and [Pokhara University-affiliated project](https://journal.ncit.edu.np/index.php/icicset/article/view/105) are leads for original footage, with no verified downloadable city camera archive. The [Kaggle collection with an Aug-3_night folder](https://www.kaggle.com/datasets/ishworsubedii/monkey-and-person-detection) describes scraped images and does not establish night provenance.

## Separate checks for annotation review

Look under `data/research/checks/`. Each folder has a validation-only YAML and per-image label files. These 193 examples have 204 boxes, of which 111 are below 1% area. The packs have not been blended into training. Reviewed hashes screen against the development set but do not guarantee independence. Keep every sequence or observation together. Review visibility, class and box geometry before scoring. Real nighttime infrared video remains untested.

| Folders | Images | Purpose |
|---|---:|---|
| nepal_open, nepal_nc | 48 | Draft manual boxes on 25 rhesus, four Assamese and 19 Himalayan langur photographs. |
| farms_open, farms_nc | 6 | Draft manual boxes on selected field observations. |
| wcs_local_species_abroad | 18 | Three rhesus and 15 Assamese photographs from Laos. |
| wcs_distant_proxy | 60 | 107 small boxes on other macaques, one frame per selected sequence. Small pixel area is a distance proxy. |
| wcs_night_proxy | 4 | Dark or flash-lit examples of other macaques. Three share a site and short time window. Excluded 27 ambiguous timestamp candidates. |
| wcs_night_distractor | 57 | Wildlife backgrounds for confusion checks. No human-verified guarantee that every background is monkey-free. |

Source attribution is stored in `data/review/{nepal,farms}/credits.json` and `data/research/wcs/manifest.json`. Preserve the photo-specific terms. NC examples are restricted to eligible noncommercial research. The provisional Nepal rectangles are recorded on a 300 × 200 review grid in `data/review/nepal/draft-boxes.json`. Farm rectangles use a 320 × 240 grid. They need a second annotator before use as ground truth.

## Reproduction and remaining decisions

Run `scripts/nepal_photos.py`, `scripts/farm_photos.py` and `scripts/camera_review.py` for new source collection. These use public APIs whose records can change. Preserve the local snapshot, draft annotations and credit records. With those and the existing unified release present, `python scripts/review_sets.py` regenerates the screened list and provisional checks. The private annotations and images are excluded from Git. Run `python scripts/build_dataset.py verify` to audit the original release.

Before a model decision, prioritize an independently reviewed collection of local sightings and empty camera hours. Count visits by species, ward setting, lighting, extent of occlusion and pixel height. Preserve natural frequencies for evaluation. For development, expand underrepresented species and distant animals until recall can be estimated for each group. Do not discard rare species to match a small observational sample. See the [field protocol](pokhara-methodology.md) for approval, sampling and evaluation criteria.
