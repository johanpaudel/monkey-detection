"""Unit tests for training data preparation, IR/low-light augmentation, and sliced evaluation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate  # noqa: E402
import train  # noqa: E402


class TrainAndEvalTests(unittest.TestCase):
    def test_prepare_training_data_default_and_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            work = Path(tmp) / "out"
            root.mkdir()
            (root / "data.yaml").write_text("train: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['monkey']\n", encoding="utf-8")

            rows = [
                {"uid": "leg1", "split": "train", "source": "legacy", "license": "CC BY 4.0", "width": 640, "height": 640, "boxes": [[0.5, 0.5, 0.2, 0.2]]},
                {"uid": "ok1", "split": "train", "source": "observation", "license": "CC BY 4.0", "width": 1280, "height": 720, "boxes": [[0.5, 0.5, 0.2, 0.2]]},
                {"uid": "ok2", "split": "train", "source": "observation", "license": "CC BY 4.0", "width": 1280, "height": 720, "boxes": [[0.5, 0.5, 0.2, 0.2]]},
                {"uid": "ok3", "split": "train", "source": "observation", "license": "CC BY 4.0", "width": 1280, "height": 720, "boxes": [[0.5, 0.5, 0.2, 0.2]]},
                {"uid": "nc1", "split": "train", "source": "PriMAT", "license": "CC BY-NC-SA 4.0", "width": 1280, "height": 720, "boxes": [[0.5, 0.5, 0.2, 0.2]]},
                {"uid": "bg_h1", "split": "train", "source": "WCS", "license": "CDLA-Permissive-1.0", "width": 1280, "height": 720, "boxes": []},
            ]
            (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            yp_default, st_default = train.prepare_training_data(root, work)
            self.assertEqual(yp_default, root / "data.yaml")
            self.assertEqual(st_default["train_images"], 6)
            self.assertEqual(st_default["noncommercial_images"], 1)

            yp_clean, st_clean = train.prepare_training_data(
                root, work, exclude_legacy=True, exclude_noncommercial=True
            )
            txt = (work / "train_filtered.txt").read_text(encoding="utf-8")
            self.assertEqual(yp_clean, work / "filtered_data.yaml")
            self.assertNotIn("leg1.jpg", txt)
            self.assertNotIn("nc1.jpg", txt)
            self.assertEqual(st_clean["train_images"], 4)
            self.assertEqual(st_clean["monkey_images"], 3)
            self.assertEqual(st_clean["hard_negatives"], 1)
            self.assertEqual(st_clean["noncommercial_images"], 0)
            self.assertEqual(st_clean["square_pct"], 0.0)

    def test_ir_lowlight_augment(self):
        img = np.full((32, 32, 3), 200, dtype=np.uint8)
        img[:, :, 2] = 100
        out = train.apply_ir_lowlight_augment(img, np.random.default_rng(7), p_ir=1.0, p_dark=1.0)
        self.assertEqual(out.shape, (32, 32, 3))
        self.assertTrue(np.array_equal(out[:, :, 0], out[:, :, 1]))
        self.assertLess(float(out.mean()), float(img.mean()))

    def test_compute_slice_report(self):
        rows = [
            {
                "uid": "v_small",
                "split": "valid",
                "source": "WCS",
                "species": "Macaca assamensis",
                "width": 1000,
                "height": 1000,
                "boxes": [[0.08, 0.5, 0.02, 0.02]],
            },
            {
                "uid": "v_hector",
                "split": "valid",
                "source": "observation",
                "species": "Semnopithecus hector",
                "width": 1000,
                "height": 1000,
                "boxes": [[0.5, 0.5, 0.2, 0.2]],
            },
            {
                "uid": "v_bg_crop",
                "split": "valid",
                "source": "crop",
                "species": "unspecified",
                "width": 1000,
                "height": 1000,
                "boxes": [],
            },
            {
                "uid": "t_bg_field",
                "split": "test",
                "source": "field",
                "species": "unspecified",
                "width": 1000,
                "height": 1000,
                "boxes": [],
            },
        ]
        preds = {
            "v_small": [{"xywhn": [0.08, 0.5, 0.02, 0.02], "conf": 0.6}],
            "v_hector": [],
            "v_bg_crop": [{"xywhn": [0.2, 0.2, 0.1, 0.1], "conf": 0.4}],
            "t_bg_field": [],
        }
        photometrics = {
            "v_small": (40.0, True),
            "v_hector": (120.0, False),
            "v_bg_crop": (130.0, False),
            "t_bg_field": (110.0, False),
        }
        rep = evaluate.compute_slice_report(rows, preds, iou_thresh=0.5, conf_thresh=0.25, imgsz=960, photometrics=photometrics)
        self.assertEqual(rep["species"]["valid"]["Semnopithecus hector"]["fn"], 1)
        self.assertEqual(rep["scale_at_imgsz"]["valid"]["lt_32px"]["recall"], 1.0)
        self.assertEqual(rep["spatial"]["valid"]["outer_15pct_border"]["recall"], 1.0)
        self.assertEqual(rep["photometrics"]["valid"]["monochrome_ir"]["tp"], 1)
        self.assertEqual(rep["background_sources"]["crop"]["bg_fp_image_rate"], 1.0)
        self.assertEqual(rep["background_sources"]["field"]["bg_fp_image_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
