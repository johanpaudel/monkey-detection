import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from monkey_detector.cli import (
    TemporalAlertFilter,
    detections,
    filter_boxes_by_roi,
    main as cli_main,
    parse_roi,
    process_video,
    resolve_source,
)
from monkey_detector.stream import is_live_stream_source, resolve_webhook_url
from monkey_detector.tracker import MonkeyTracker


class SourceTests(unittest.TestCase):
    def test_local_file_and_webcam(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.jpg"
            path.touch()
            self.assertEqual(resolve_source(str(path), None), str(path))
        self.assertEqual(resolve_source("0", None), 0)

    def test_missing_file(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            resolve_source("missing.jpg", None)

    def test_env_camera_url_keeps_password_out_of_error(self):
        with patch.dict(os.environ, {"CAMERA_URL": "rtsp://user:secret@10.0.0.2/stream"}):
            self.assertEqual(resolve_source(None, "CAMERA_URL"), os.environ["CAMERA_URL"])
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "CAMERA_URL"):
                resolve_source(None, "CAMERA_URL")

    def test_rejects_invalid_choice_and_scheme(self):
        with self.assertRaises(ValueError):
            resolve_source(None, None)
        with self.assertRaises(ValueError):
            resolve_source("ftp://host/file", None)


class RecordTests(unittest.TestCase):
    def test_empty_record(self):
        result = type("Result", (), {"boxes": [], "names": {0: "monkey"}})()
        self.assertEqual(detections(result, frame_index=7),
                         {"detections": [], "count": 0, "frame_index": 7})

    def test_roi_filtering_and_temporal_alert_cooldown(self):
        roi = parse_roi("0.0,0.5;1.0,0.5;1.0,1.0;0.0,1.0")
        objs = [
            {"xyxy": [10, 10, 40, 40], "confidence": 0.9},   # bottom y=40 outside [50..100]
            {"xyxy": [20, 60, 50, 95], "confidence": 0.85},  # bottom y=95 inside [50..100]
        ]
        kept = filter_boxes_by_roi(objs, roi, 100, 100)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["xyxy"], [20, 60, 50, 95])

        filt = TemporalAlertFilter(min_hits=2, window=3, cooldown_seconds=10.0)
        self.assertFalse(filt.update(True, 1.0))
        self.assertTrue(filt.update(True, 2.0))
        self.assertFalse(filt.update(True, 5.0))   # blocked by 10s cooldown
        self.assertTrue(filt.update(True, 12.5))   # cooldown elapsed

    def test_cli_imgsz_and_iou_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "w.pt"
            img = Path(directory) / "x.jpg"
            weights.touch()
            img.touch()
            with self.assertRaises(SystemExit):
                cli_main(["--model", str(weights), "--source", str(img), "--imgsz", "16"])
            with self.assertRaises(SystemExit):
                cli_main(["--model", str(weights), "--source", str(img), "--iou", "1.5"])

    def test_monkey_tracker_counting_smoothing_and_event_reset(self):
        tracker = MonkeyTracker(min_hits=2, max_age=3, smooth_window=3, event_gap_seconds=60.0)
        m1 = {"xyxy": [100.0, 100.0, 160.0, 180.0], "confidence": 0.9}
        m2 = {"xyxy": [300.0, 120.0, 360.0, 200.0], "confidence": 0.85}
        m3 = {"xyxy": [500.0, 140.0, 560.0, 220.0], "confidence": 0.8}

        c1 = tracker.update([m1, m2, m3], 800, 600, timestamp=10.0)
        self.assertEqual(c1["monkey_count"], 3)
        self.assertIsNone(m1["track_id"])

        # Same 3 monkeys move slightly plus one transient 1-frame FP box
        m1b = {"xyxy": [112.0, 104.0, 172.0, 184.0], "confidence": 0.91}
        m2b = {"xyxy": [310.0, 122.0, 370.0, 202.0], "confidence": 0.86}
        m3b = {"xyxy": [508.0, 142.0, 568.0, 222.0], "confidence": 0.82}
        fp_box = {"xyxy": [20.0, 20.0, 45.0, 45.0], "confidence": 0.51}
        c2 = tracker.update([m1b, m2b, m3b, fp_box], 800, 600, timestamp=11.0)
        self.assertEqual(c2["monkey_count"], 4)
        self.assertEqual({m1b["track_id"], m2b["track_id"], m3b["track_id"]}, {1, 2, 3})
        self.assertIsNone(fp_box["track_id"])

        # Frame 3 without transient box -> median over [3, 4, 3] smooths out the spike back to 3
        m1c = {"xyxy": [120.0, 106.0, 180.0, 186.0], "confidence": 0.92}
        m2c = {"xyxy": [315.0, 124.0, 375.0, 204.0], "confidence": 0.87}
        m3c = {"xyxy": [512.0, 144.0, 572.0, 224.0], "confidence": 0.83}
        c3 = tracker.update([m1c, m2c, m3c], 800, 600, timestamp=12.0)
        self.assertEqual(c3["monkey_count"], 3)
        self.assertEqual(c3["smoothed_count"], 3)
        self.assertEqual({m1c["track_id"], m2c["track_id"], m3c["track_id"]}, {1, 2, 3})

        # Quiet gap >= 60s starts a fresh raid event with 1 monkey while session_unique_count stays >= 4
        m_next = {"xyxy": [220.0, 200.0, 280.0, 280.0], "confidence": 0.88}
        c4 = tracker.update([m_next], 800, 600, timestamp=80.0)
        tracker.update([dict(m_next)], 800, 600, timestamp=81.0)
        c5 = tracker.update([dict(m_next)], 800, 600, timestamp=82.0)
        self.assertEqual(c4["event_peak_count"], 1)
        self.assertEqual(c5["event_unique_count"], 1)
        self.assertGreaterEqual(c5["session_unique_count"], 4)

    def test_webhook_env_and_stream_detection(self):
        self.assertTrue(is_live_stream_source(0))
        self.assertTrue(is_live_stream_source("rtsp://user:pw@10.0.0.5/stream"))
        self.assertFalse(is_live_stream_source("clip.mp4"))

        with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "https://example.com/hook?secret=abc"}):
            self.assertEqual(resolve_webhook_url("ALERT_WEBHOOK_URL"), "https://example.com/hook?secret=abc")
        with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "ftp://example.com/secret"}):
            with self.assertRaisesRegex(ValueError, "http or https"):
                resolve_webhook_url("ALERT_WEBHOOK_URL")

    def test_process_video_counting_and_alert_snapshots(self):
        import cv2

        class FakeTensor:
            def __init__(self, vals):
                self._vals = vals
            def item(self):
                return self._vals
            def tolist(self):
                return self._vals

        class FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = FakeTensor(cls_id)
                self.conf = FakeTensor(conf)
                self.xyxy = [FakeTensor(xyxy)]

        class FakeModel:
            def __init__(self):
                self.step = 0
            def predict(self, frame, **kwargs):
                dx = self.step * 4.0
                self.step += 1
                res = type(
                    "Res",
                    (),
                    {
                        "names": {0: "monkey"},
                        "boxes": [
                            FakeBox(0, 0.88, [40.0 + dx, 40.0, 90.0 + dx, 110.0]),
                            FakeBox(0, 0.81, [140.0 + dx, 50.0, 190.0 + dx, 120.0]),
                        ],
                    },
                )()
                return [res]

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            vid = tmp / "sample.mp4"
            out = tmp / "out"
            out.mkdir()
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (240, 160))
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                writer.write(np.zeros((160, 240, 3), dtype=np.uint8))
            writer.release()

            process_video(
                FakeModel(),
                str(vid),
                out,
                0.5,
                1,
                temporal=TemporalAlertFilter(min_hits=2, window=3, cooldown_seconds=60.0),
                camera_id="ward16",
                save_mode="alerts",
                live_latest=False,
                track_min_hits=2,
            )
            self.assertFalse((out / "annotated.mp4").exists())
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["camera_id"], "ward16")
            self.assertEqual(summary["processed_frames"], 4)
            self.assertEqual(summary["alerts_triggered"], 1)
            self.assertEqual(summary["session_peak_count"], 2)
            self.assertEqual(summary["session_unique_count"], 2)
            snaps = list((out / "alerts").glob("*.jpg"))
            self.assertEqual(len(snaps), 1)
            lines = [json.loads(l) for l in (out / "detections.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 4)
            self.assertEqual(lines[-1]["event_unique_count"], 2)


if __name__ == "__main__":
    unittest.main()

