# Monkey detection for Pokhara Metropolitan City

Research and pilot protocol · 13 December 2026 · Proposed for municipal review

**Decision requested** — Fund a field dataset and a silent pilot before buying fleet hardware or enabling public alerts. The first deliverable should be an independently reviewed set of continuous camera recordings with known visits and empty periods. No model can guarantee detection outside the field of view, behind opaque cover or during outages.

## 1. Define the service before selecting a model

The operator needs to know when at least one monkey enters an agreed part of a camera view, where it happened and whether the sighting is still current. Show a timestamped, privacy-filtered crop, camera zone and status to an authorized reviewer. One troop passing through should create one incident. Individual boxes still matter for small animals, partial sightings and crowding. Exact counts, species identification, animal identity and predictions of aggressive behavior are outside the initial claim.

Sharma and Acharya documented [rhesus macaque conflict at Pumdivumdi/Tallokodi, Kaski](https://www.nepjol.info/index.php/BANKO/article/view/21222). A [Nepal-wide conflict study](https://pubmed.ncbi.nlm.nih.gov/35576709/) provides broader context. Start with rhesus macaques and survey that locality alongside recent ward reports. Historical records cannot establish current hotspots or species frequencies. Ask municipal environment staff, community forest groups, farmers and a local primatologist to map current crossings, crops, times and other monkey species. Verify current ward boundaries before naming sites.

Use one detection class, `monkey`, covering all locally confirmed monkeys. Record species separately when defensible, including Assamese macaques or langurs if observed. A clear monkey with uncertain species stays positive. Avoid treating another local monkey as background. Report coverage by species and explicitly list untested species.

Agree on the response with ward operators. Is a sighting at a boundary early enough to act? Measure the time from boundary crossing to arrival at the protected area. If the warning comes too late, reposition the camera upstream. Detection alone cannot establish a reduction in crop losses. Evaluate that separately using comparable sites, crop calendars, incident reporting effort and a phased rollout.

## 2. Understand the existing evidence

The [project README](../README.md) reports YOLO26n after 10 epochs, precision 0.902, recall 0.847, AP50 0.909 and AP50–95 0.581 on 243 images. Keep that run for comparison. These scores were not reproduced. See the [subsequent data build](unified-dataset.md) for the new splits.

An independent file scan paired image names with YOLO labels, counted rows and calculated normalized width × height. SHA-256 compared original JPEG bytes across splits.

| Split | Images | Boxes | Empty labels | Boxes under 1% of frame |
|---|---:|---:|---:|---:|
| Train | 9,732 | 12,612 | 0 | 810 |
| Validation | 974 | 1,264 | 0 | 114 |
| Test | 243 | 327 | 0 | 27 |

No validation or test JPEG matched a training file byte for byte. Visual review confirmed the same photograph in test `monkey1005` and train `monkey4527` with different image quality. The [existing audit](dataset-audit.md) flags 161/243 test images at perceptual distance ≤4. Treat these as candidates for review. Hash similarity cannot prove identity or quantify score inflation. The export also contains augmented training views and no explicitly labeled empty scenes. Only 810/12,612 training boxes (6.4%) are below 1% area. Measure the actual field size distribution before deciding how much to keep.

## 3. Design the camera network as part of the experiment

1. **Survey one site first.** Walk each approach with permission. Sketch the intended zone and blind spots. Record native stream dimensions, actual frame cadence, lens, mounting height, angle, bitrate, compression, night mode, connectivity and power. Check branches, roof edges, glare, backlighting and rain on the lens. Never bait or chase animals.
2. **Measure effective detail.** Place a known-size reference at safe, measured points across the zone, for example 5, 15, 25 and 40 m where applicable. Then measure real monkey body heights in native and resized frames. A 36-pixel animal in a 1920-wide stream becomes roughly 12 pixels at width 640 and 24 at 1280 with proportional scaling. A higher input size cannot restore detail lost in capture. Narrow the view or add a second angle if observers cannot reliably distinguish the animal.
3. **Define a coverage map.** Report body height excluding tail in native bands <16, 16–31, 32–63 and ≥64 pixels, plus distance where calibrated. Keep the full box for training. Locate the weakest usable band empirically. Draw the supported area before testing and publish excluded routes and hours. Include brief and distant sightings in the full-view report.
4. **Expand across independent locations.** A starter design uses 12 locations across crop/forest boundaries, roofs and walls, and roadside/tree crossings. Assign two development, one validation and one sealed test location per setting. Keep adjacent cameras on the same route together. This small design tests feasibility. Add independent sites before estimating citywide reliability.

### Authorization and handling

Before recording, have the municipality document purpose, site permission, lawful access, notices, retention, footage reuse for training, contractor access and deletion. Nepal’s [Privacy Act, sections 9 and 20](https://hmis.gov.np/media/22/03_The-Privacy-Act-2075-2018.pdf) addresses residential cameras, public notice and excluded private spaces. Verify the [Home Ministry CCTV procedure and amendments](https://moha.gov.np/post/cctv-camera-installation-and-operation-procedural-2072) and current requirements with the [Kaski District Administration Office](https://daokaski.moha.gov.np/) and municipal counsel. Confirm any applicable registration and storage requirements before setting a retention period.

Disable audio, exclude private interiors, mask irrelevant areas before storage where feasible and restrict original footage to authorized staff. Use pseudonymous site IDs, separate the location key, encrypt transfers and storage, log access, and test deletion including backups. Keep real clips, credentials and location keys outside Git and public notebooks. Use an approved private environment for local training. Residents should receive only authorized area-level information. No public live feed or automatic deterrent is needed.

## 4. Build the dataset

### Ranked external sources

No public collection verified in this review combines Pokhara fixed-camera footage, exhaustive monkey boxes, continuous empty hours and event timestamps. The following sources address specific gaps. The [subsequent data build](unified-dataset.md) documents actual acquisitions. Deployment rights require separate review.

| Priority and source | Evidence and intended use | Limitation or action |
|---|---|---|
| 1 · [MacaquePose download](https://www.pri.kyoto-u.ac.jp/datasets/macaquepose/index.html) and [paper](https://www.frontiersin.org/journals/behavioral-neuroscience/articles/10.3389/fnbeh.2020.581154/full) | 13,083 photos, 16,393 macaques with instance masks and keypoints. Convert each complete mask to a tight box. [An independent conversion project](https://github.com/gau-nernst/macaque-detection) identifies rhesus subsets ZooC and ZooD. Verify against the archive first. | Mixed zoo and web sources. Check the bundled readme and image rights. Inspect crowded masks, missing individuals and overlap with web datasets. |
| 2 · [PriMAT data](https://doi.org/10.25625/CMQY0Q) and [study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347669) | Wild Assamese macaque videos from Thailand with frame-level tracking labels. Use the macaque subset to challenge tracking during jumps, overlap and occlusion. | Exclude lemurs. Preserve the authors’ evaluation sequences for external testing. Confirm repository terms. Species and viewpoint differ from local targets. |
| 3 · [Intruder Detection on Kaggle](https://www.kaggle.com/datasets/tarunbisht11/intruder-detection) and [class inventory](https://datasetninja.com/intruder-detection) | 14,478 images across four classes, including 3,569 monkey boxes in 2,565 images. Useful for monkey versus dog, cat and person confusion. | Kaggle lists Open Database and Database Contents terms. Check underlying sources. Manually verify absence before converting other classes to empty targets. |
| 4 · [MagotSeg](https://catalogue.theia.data-terra.org/meta/da1571bf-5290-4236-b92d-a2c094aeb384) | Barbary macaque zoo frames, boxes, masks and per-video camera/weather metadata. Try as an auxiliary camera-view dataset. | Different species and enclosure backgrounds. Group by recording and verify rights. Retain only if local validation improves. |
| 5 · [Current Roboflow v2](https://universe.roboflow.com/aaa-bpy7y/monkey-8wuhp/dataset/2) | Already local. Compare a curated subset against omitting it entirely. | YAML states CC BY 4.0. Resolve source rights for stock and broadcast material. Quarantine unclear images, distorted views, incomplete labels and unrelated species. |

For every source record version, URL, file checksums, creator, attribution, permitted uses, restrictions and approval. Separate research-only data from deployment training. Review [Ultralytics licensing options](https://www.ultralytics.com/pricing) for software and weights before procurement. Keep a fully traceable local-only training option.

### Pokhara collection and labeling protocol

- **Sample time before looking for monkeys.** Preselect continuous shifts across sites, weekdays, weather and hours. Include quiet days, harvest periods, dry conditions, monsoon rain, dawn, dusk and infrared if night coverage is proposed. Maintain a separate incident-enriched set from reports for training and stress tests. Never estimate natural precision from this enriched set.
- **Size by independent visits.** Start development with 200 distinct visits distributed across the six development sites and at least 100 hours of reviewed background across settings. These are planning targets. Estimate visits per camera-day after two weeks and revise the collection duration. Continue collecting underrepresented conditions and plot improvement against additional visits. Thousands of adjacent frames from one troop count as one visit.
- **Preserve context.** Keep authorized original sequences with capture times and pre/post-event context. Start training extraction at 1–2 frames/s, sampling more densely during jumps, entry and occlusion. Cap redundant frames per visit. Review evaluation footage continuously at original cadence with slow replay for ambiguous crossings.
- **Label consistently.** Draw one tight box around each animal’s visible pixels including visible tail. Never infer hidden limbs. Mark truncation, occlusion, infant, group size, light, weather and zone membership. Assign within-clip track IDs on evaluation sequences. Mark unresolvable clusters and ambiguous animals for adjudication. Exclude unresolved frames from ordinary training if the trainer cannot ignore regions. Save empty labels only after confirming absence across the full training view.
- **Collect difficult negatives.** Include dogs, goats, cats, birds, people bending, bags, fluttering clothes, wires, moving leaves, wet reflections, headlights, insects and compression errors. Compare 10% and 30% reviewed negative frames in training batches. Retain actual prevalence in test streams.
- **Check quality.** Independently double-label 10% of training clips stratified by site and scale. Double-review all benchmark shifts without seeing predictions. Reconcile missing animals, count, box IoU, event onset and species disagreements. If more than 5% of audited visible animals are missed by either reviewer, retrain annotators and recheck that batch. Publish unresolved counts and sensitivity to disputed events.
- **Prevent leakage.** Assign groups before extraction or augmentation. Keep entire sites, overlapping views, visits, sessions and derivatives together. For internet sources combine source IDs, byte hashes, mirrored perceptual hashes and visual review of similarity clusters. Quarantine suspected cross-split matches. Reserve a later period on familiar sites as a separate time test. A custodian should hold test labels until model, thresholds and masks are frozen.

Minimum manifest fields per clip, with separate timestamped box and event tables

```text
clip_id,source_id,rights_id,site_id,route_id,camera_id,session_id,start_utc,end_utc,width,height,fps,weather,light,zone_version,split,sha256,review_status
clip_id,time_ms,track_id,xmin,ymin,xmax,ymax,body_height_px,species,occlusion,truncated,in_zone,review_status
event_id,camera_id,zone_id,start_utc,end_utc,peak_count,visibility,review_status
```

Use UTC for joins and Asia/Kathmandu for field logs. Store pixel coordinates in native resolution. Reject broken timestamps, duplicate IDs, invalid boxes, unmatched labels and split conflicts before training.

## 5. Run controlled experiments

The key question is which setup catches the most visits within the operator’s false-alert budget on new cameras. [Recognition in Terra Incognita](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Beery_Recognition_in_Terra_ECCV_2018_paper.php) motivates holding out camera locations. [PriMAT](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347669) found transfer varied across primate datasets. Treat each proposed improvement as an experiment.

| Run | Change one factor at a time | Decision |
|---|---|---|
| A | Recover original weights and replay on local validation. Train a fresh generic-pretrained YOLO26n at 640 using only local development data. | Establish historical and reproducible local baselines. Skip historical replay if weights are unavailable. |
| B | Compare adding curated v2, MacaquePose and then other approved sources individually before identical local fine-tuning. | Drop sources that hurt small-target recall or increase false alerts at equal recall. |
| C | Compare 640, 960 and 1280 with aspect ratio preserved, then nano versus small at the best feasible resolution. | Record recall by pixel band, GPU memory, power, stream count and end-to-end delay. |
| D | Compare a full view with overlapping crops on distant routes using [SAHI](https://arxiv.org/abs/2202.06934). Merge tile duplicates in original coordinates. | Keep tiling only if boundary misses and latency stay acceptable. Compare with a better lens. |
| E | Compare single-frame decisions, simple temporal voting and [ByteTrack](https://arxiv.org/abs/2110.06864) with voting. Test 5 and 10 processed frames/s plus native-speed replay. | Measure short crossings lost through confirmation, track fragmentation, repeated alerts and false alarms. |
| F | Mine false positives and missed visits on development cameras only. Relabel and repeat the winning recipe. | Stop when extra data yields little improvement across sites or new regressions appear. |

Start with pretrained weights, consistent training budgets, validation-based early stopping and three seeds for finalists. Use plausible lighting shifts, blur, compression, scale and partial occlusion on training data only. Check that transformed small animals remain recognizable. Compare each change on the same validation streams. Log code revision, dataset hash, weights checksum, package versions, seed, preprocessing, hardware and thresholds. If all options fail, compare a second detector family under the same protocol before choosing hardware.

Select the highest validation event recall satisfying the agreed false-alert and latency limits. Break ties with worst-site recall and cost per supported stream. Check exported inference against the training runtime on identical sequences, including crowded views and tile boundaries. Verify [YOLO26 end-to-end settings](https://docs.ultralytics.com/guides/end2end-detection) and repeat after quantization.

## 6. Turn detections into timely incidents

**Proposed path** — authorized camera → timestamped decoder → privacy mask → detector → per-camera tracker → zone and time rules → incident store → operator review → approved notification.

Start with a fixed zone polygon per camera. Use the visible torso center for human zone labels and compare a box-center proxy in software. Test boundary errors explicitly. Try two matching observations in a rolling one-second window against an immediate high-confidence path for fast crossings. Use actual elapsed time. Keep one open incident while animals remain in the zone, close after 30 seconds without a sighting and issue one notification per incident ID. Replay departures, quick returns, simultaneous troops and reconnects before freezing the rule.

Keep a bounded queue that favors recent frames. Log dropped frames, clock offset, frame age, stream availability, frozen images, obstructed lenses, worker restarts and delivery acknowledgments. Reconnect with backoff, expire stale alerts and deduplicate retries. Show **unavailable** during outages. Test power loss, lost network, stalled video and server overload. Separate a local recorder from inference where authorized so missed events during processing failures can be audited.

Benchmark a shared server against local inference where connectivity is weak. For 12 streams at 5 processed frames/s, the detector must sustain 60 full-frame inputs/s before crops. Four tiles per frame raise that to 240 inputs/s without a full-frame pass. Test simultaneous decoding, inference, tracking and delivery under peak load with 25% spare capacity. At a measured 2 Mbit/s, one continuous stream uses about 21.6 GB/day before overhead. Multiply by actual cameras and approved retention. Obtain local quotes after the load test.

## 7. Score the service on unseen continuous footage

Freeze a scoring specification before the sealed test. Record every visible visit, including those too brief or small for the intended service. A visit begins at the first visible in-zone animal and ends at the last visible animal before a gap of 30 seconds or more. Split by camera and zone. Evaluate cross-camera deduplication separately at the operator level.

1. Independent reviewers mark visits before predictions are revealed. Review all alarms against synchronized originals. Inspect non-alert periods equally. Reconcile disagreements with a third reviewer.
2. Match each incident once to the earliest unmatched visit in the same camera and zone with supporting imagery of that monkey during the visit. Require delivery by five seconds after onset for a timely hit. Record later valid deliveries as late. Label unmatched alerts as spurious or duplicate. A dog alert coinciding with a real monkey cannot earn a hit.
3. Report timely recall = timely matched visits / all confirmed visits. Also report eventual recall, precision = unique correct incidents / all delivered alerts, and nuisance rate = (spurious + duplicate alerts) / online monitored hours × 24. Show raw counts, false alerts on verified empty hours separately, and precision at natural prevalence. Count missed known visits during inference failures. Mark unrecoverable video as unknown and report lost hours.
4. Measure capture-to-receipt p50, p95 and p99 for all correct alerts including late ones. Report operator review and downstream delivery separately. Measure availability as usable, timely processed hours / scheduled hours. Track detection AP50–95, per-animal recall at IoU 0.5 and track breaks as diagnostics. One detected adult can conceal many missed juveniles in event recall.
5. Break down results by site, pixel size, distance, duration, weather, species, occlusion, group size and day/night. Publish both pooled and equal-site averages. Show uncertainty using resampling by site and day with repeat visits grouped. With very few sites, report individual sites and collect more before claiming generalization.

### Proposed acceptance gates for a limited operator pilot

These are engineering proposals to negotiate with the city. They are neither legal standards nor measured performance. Apply them to the predeclared operating area and hours. Report all excluded observations separately.

| Measure | Proposed gate |
|---|---|
| Timely event recall | ≥95% overall, lower 95% confidence bound ≥90%, and ≥90% observed in each supported setting |
| Alert precision | ≥95% on representative continuous streams |
| Nuisance alerts | Upper one-sided 95% rate bound ≤0.05 per online camera-day |
| Delay | p95 capture to operator receipt ≤5 seconds |
| Availability | ≥99% of scheduled hours per camera with outages visibly flagged |
| Evidence | Plan for ≥200 held-out visits and ≥100 online camera-days, with ≥30 visits per supported setting. Extend sampling for wide intervals or uncovered conditions. |

**Interpretation.** At 190 timely hits in 200 independent visits, a two-sided Wilson 95% interval is about 91.0–97.3%. Repeated routes can make that interval optimistic. At zero nuisance alerts in 100 camera-days, the one-sided Poisson upper bound is −ln(0.05)/100 ≈ 0.030 per day under a constant independent rate. Inspect clustering by day, site and weather. Extend exposure if independence is implausible. A bootstrap of all-zero counts alone gives misleading certainty.

At 100 cameras, 0.05 nuisance alerts per camera-day could produce five unwanted alerts daily. If the city tolerates only one per day, aim for 0.01 and plan roughly 300 camera-days even with zero observed failures under the same Poisson assumption. For daylight-only operation, two 12-hour shifts equal one camera-day. If an important subgroup lacks evidence, keep it in silent monitoring. Never silently narrow coverage after seeing failures.

## 8. Delivery and accountability

| Phase | Owner and deliverable | Exit decision |
|---|---|---|
| Weeks 1–2 | City lead, ward staff, privacy reviewer and wildlife specialist agree target zones, species policy, alert budget, permissions and response procedure. | Approve one-site survey and name the test custodian. |
| Weeks 3–4 | Field engineer and annotators measure one camera, review continuous footage, estimate visit frequency and test label agreement. | Adjust lens, staffing and collection period. Freeze location assignments before expansion. |
| Week 5 onward | Data team collects across settings. ML team runs development experiments. Operations team implements replay, health monitoring and an incident log. | Freeze a candidate and its operating limits once validation passes. |
| Independent evaluation | Custodian runs sealed site and future-date tests plus a live silent trial for at least 30 consecutive days and until evidence gates are met. | Publish misses, nuisance examples, downtime, cost and uncertainty. Failed versions require fresh independent confirmation after changes. |
| Limited service | Operators review each incident, record action and invite feedback through an approved channel. | Expand ward by ward only after local commissioning. Resident notifications need separate authorization and delivery tests. |

Keep daily health checks, weekly random reviews of quiet periods and monthly reports by camera. Recheck after lens movement, pruning, seasonal change or firmware updates. Pause affected alerts on privacy faults, stale feeds or sustained gate failures. Roll back to the last validated version or silent operation. Maintain a model card, rights register, camera coverage maps, test report and rollback log for each release.

**First field deliverable** — One approved camera, a measured coverage map, a reviewed continuous shift containing quiet periods, and a separate set of confirmed crossings as they occur. Use these to estimate pixel size, visit frequency, annotation cost and the required time horizon before committing to a fleet.
