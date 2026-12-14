# Monkey Detection

An early prototype for detecting monkeys in images and camera footage. The intended municipal system will manage cameras, approved residents, detection records, and alerts centrally.

## Current status

**Dataset release 6** contains 7,548 image–label pairs. The default training list contains 2,509 monkey images, 470 hard negatives and 157 easy negatives (approximately 80/15/5). See the [release report](docs/release-6.md), [EDA dashboard](docs/eda-release-6.svg) and [local data guide](data/README.md).

Use `data/unified/data.yaml` for the active dataset. It selects 5,053 training, validation and test images. The 613 noncommercial research images stay separate. Open the [offline gallery](data/unified/review.html) on the machine holding the images to review boxes. Images stay outside Git. Draft training boxes still need independent review.

See the [Pokhara research and pilot methodology](docs/pokhara-methodology.md) for dataset sources, camera selection, independent evaluation and proposed deployment criteria.

The first YOLO26n pilot was trained for 10 epochs on Roboflow Monkey v2. On its 243 held-out images, precision was 0.902, recall 0.847, mAP@50 was 0.909, and mAP@50–95 was 0.581. These results do not establish performance on municipal cameras. That pilot dataset contains other primates and lacks verified empty scenes.

- [Kaggle training notebook](https://www.kaggle.com/code/johanpaudel005/monkey-detection-v1/edit)
- [Source dataset](https://universe.roboflow.com/aaa-bpy7y/monkey-8wuhp/dataset/2)

## Run the local prototype

Use Python 3.10 or newer. Create a virtual environment, then install the project with `python -m pip install -e .`. Download the trained `best.pt` from Kaggle into `models/best.pt`. Model weights and camera passwords stay outside Git.

```sh
python -m monkey_detector --model models/best.pt --source sample.jpg --output outputs
python -m monkey_detector --model models/best.pt --source sample.mp4 --output outputs
python -m monkey_detector --model models/best.pt --source 0 --output outputs
```

Set the private `CAMERA_URL` environment variable for an authorized IP camera, then run `python -m monkey_detector --model models/best.pt --source-env CAMERA_URL --output outputs`. Do not paste a credential-bearing camera URL into shared commands or issues. Stills produce an annotated JPEG and a JSON record. Video and camera streams produce an annotated MP4 and JSON Lines records. Press Ctrl+C to stop a live feed. This prototype has no remote streaming or alert delivery.

## Layout

- `src/monkey_detector/` contains inference code.
- `tests/` checks source parsing and output records.
- `docs/architecture.md` describes the planned municipal system.
- `docs/field-testing.md` lists the measurements needed before an outdoor pilot.
- `models/` and `outputs/` are local, ignored directories.

## Next milestones

1. Collect permitted clips from target cameras and monkey-free scenes.
2. Review species, boxes, and the independence of train and test splits.
3. Measure missed monkeys and false alarms by site and distance.
4. Add central camera workers, authorized streaming, a database, and alerts.
5. Pilot one site before expanding to several locations.
