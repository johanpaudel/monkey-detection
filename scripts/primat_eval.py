"""Sample PriMAT evaluation videos at 5 fps. Research only, CC BY-NC-SA 4.0."""
from collections import defaultdict
from pathlib import Path
import json
import io
import tarfile

import av
from PIL import Image

root = Path("data/research/primat-research")
metadata = json.loads(Path("data/research/auxiliary.json").read_text())["primat"]
for kind in ("images", "labels"):
    (root / "val" / kind).mkdir(parents=True, exist_ok=True)

stats = {}
with tarfile.open("data/raw/primat-eval.tar") as t:
    for clip, spec in metadata["clips"].items():
        gt = defaultdict(list)
        lines = t.extractfile(f"macaque_videos_eval/{clip}/gt/gt.txt").read().splitlines()
        for line in lines:
            frame, _, x, y, w, h, active, cls, _ = map(float, line.split(b","))
            assert active == cls == 1 and 0 <= x < x+w <= 1920 and 0 <= y < y+h <= 1080
            gt[int(frame)].append(((x+w/2)/1920, (y+h/2)/1080, w/1920, h/1080))
        payload = t.extractfile(f"macaque_videos_eval/Videos/{clip}.mp4").read()
        frames = boxes = small = 0
        with av.open(io.BytesIO(payload)) as video:
            stream = video.streams.video[0]
            stream.thread_count = 3
            for n, frame in enumerate(video.decode(stream), 1):
                assert (frame.width, frame.height) == (1920,1080)
                if (n-1) % 6 or not gt[n]:
                    continue
                name = f"{clip}_{n:04}"
                image = root / "val/images" / (name+".jpg")
                frame.to_image().save(image, quality=93)
                with Image.open(image) as check:
                    check.verify()
                txt = "".join("0 " + " ".join(f"{x:.9f}" for x in b) + "\n" for b in gt[n])
                (root / "val/labels" / (name+".txt")).write_text(txt)
                frames += 1
                boxes += len(gt[n])
                small += sum(w*h < .01 for _,_,w,h in gt[n])
        if n != spec["frames"]:
            raise ValueError((clip, n, spec["frames"]))
        stats[clip] = dict(images=frames, boxes=boxes, small=small)
        print(clip, stats[clip], flush=True)

stats["total"] = {key: sum(v[key] for v in stats.values()) for key in ("images","boxes","small")}
print(stats["total"])
(root/"data.yaml").write_text("# PriMAT evaluation only. CC BY-NC-SA 4.0\ntrain: null\nval: val/images\nnames: ['monkey']\n")
(root/"eda.json").write_text(json.dumps(stats, indent=2)+"\n")
(root/"NOTICE.txt").write_text("Adapted from PriMAT, https://doi.org/10.25625/CMQY0Q by Richard Vogg.\n"
    "CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/\n"
    "Converted video to JPEG and active tracking annotations to YOLO at 5 fps. For evaluation only.\n")
