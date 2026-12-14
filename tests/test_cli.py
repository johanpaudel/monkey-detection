import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from monkey_detector.cli import TemporalAlertFilter, detections, filter_boxes_by_roi, parse_roi, resolve_source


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


if __name__ == "__main__":
    unittest.main()

