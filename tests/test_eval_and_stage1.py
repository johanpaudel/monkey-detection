"""Synthetic unit tests for sliced evaluation and Stage-1 training configuration."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_slices as eval_s  # noqa: E402
import train_stage1 as stage1  # noqa: E402


class EvalAndStage1Tests(unittest.TestCase):
    def test_assert_data_yaml_rejects_research(self):
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "data.yaml"
            yp.write_text("train: research/images\nval: valid/images\nnc: 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "research"):
                eval_s.assert_data_yaml_excludes_research(yp)

    def test_compute_slice_report_all_slices(self):
        rows = [
            {
                "uid": "v_small",
                "split": "valid",
                "source": "WCS",
                "context": "small_border_r5",
                "species": "Macaca assamensis",
                "license": "CDLA-Permissive-1.0",
                "width": 1000,
                "height": 1000,
                "boxes": [[0.08, 0.5, 0.02, 0.02]],  # ~19.2 px at 960, outer 15% border, <1% area
            },
            {
                "uid": "v_hector",
                "split": "valid",
                "source": "observation",
                "context": "observation",
                "species": "Semnopithecus hector",
                "license": "CC BY 4.0",
                "width": 1000,
                "height": 1000,
                "boxes": [[0.5, 0.5, 0.2, 0.2]],  # 192 px, center quarter
            },
            {
                "uid": "v_bg_crop",
                "split": "valid",
                "source": "crop",
                "context": "rice",
                "species": "unspecified",
                "license": "Other",
                "width": 1000,
                "height": 1000,
                "boxes": [],
            },
            {
                "uid": "t_bg_field",
                "split": "test",
                "source": "field",
                "context": "agricultural",
                "species": "unspecified",
                "license": "CC BY-SA 4.0",
                "width": 1000,
                "height": 1000,
                "boxes": [],
            },
            {
                "uid": "r_primat",
                "split": "research",
                "source": "PriMAT",
                "context": "eval",
                "sequence": "clip_1",
                "region": "Pokhara vicinity",
                "species": "Macaca assamensis",
                "license": "CC BY-NC-SA 4.0",
                "width": 1000,
                "height": 1000,
                "boxes": [[0.5, 0.5, 0.1, 0.1]],
            },
        ]
        preds = {
            "v_small": [{"xywhn": [0.08, 0.5, 0.02, 0.02], "conf": 0.6}],
            "v_hector": [],  # FN
            "v_bg_crop": [{"xywhn": [0.2, 0.2, 0.1, 0.1], "conf": 0.4}],  # FP
            "t_bg_field": [],
            "r_primat": [{"xywhn": [0.5, 0.5, 0.1, 0.1], "conf": 0.7}],
        }
        photometrics = {
            "v_small": (40.0, True),
            "v_hector": (120.0, False),
            "v_bg_crop": (130.0, False),
            "t_bg_field": (110.0, False),
            "r_primat": (100.0, False),
        }
        rep = eval_s.compute_slice_report(rows, preds, iou_thresh=0.5, conf_thresh=0.25, imgsz=960, photometrics=photometrics)
        self.assertTrue(rep["partitions"]["research"]["noncommercial_eval_only"])
        self.assertEqual(rep["species"]["valid"]["Semnopithecus hector"]["fn"], 1)
        self.assertEqual(rep["scale_at_imgsz"]["valid"]["lt_32px"]["recall"], 1.0)
        self.assertEqual(rep["spatial"]["valid"]["outer_15pct_border"]["recall"], 1.0)
        self.assertEqual(rep["photometrics"]["valid"]["monochrome_ir"]["matched_tp"] if "matched_tp" in rep["photometrics"]["valid"]["monochrome_ir"] else rep["photometrics"]["valid"]["monochrome_ir"]["tp"], 1)
        self.assertEqual(rep["background_sources_valid_test"]["crop"]["bg_fp_image_rate"], 1.0)
        self.assertEqual(rep["background_sources_valid_test"]["field"]["bg_fp_image_rate"], 0.0)
        self.assertEqual(rep["operational_nepal_video"]["primat_video"]["clip_recall"], 1.0)

    def test_stage1_filter_excludes_legacy_and_research(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "unified"
            out = Path(tmp) / "stage1"
            root.mkdir()
            rows = [
                {"uid": "leg1", "split": "train", "source": "legacy", "license": "CC BY 4.0", "width": 640, "height": 640},
                {"uid": "ok1", "split": "train", "source": "observation", "license": "CC BY 4.0", "width": 1280, "height": 720},
                {"uid": "res1", "split": "research", "source": "PriMAT", "license": "CC BY-NC-SA 4.0", "width": 1280, "height": 720},
            ]
            (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            yp, stats = stage1.write_filtered_dataset_yaml(root, out, exclude_sources=("legacy",))
            txt = (out / "train_filtered.txt").read_text(encoding="utf-8")
            self.assertIn("ok1.jpg", txt)
            self.assertNotIn("leg1.jpg", txt)
            self.assertNotIn("research", txt.lower())
            self.assertEqual(stats["train_images"], 1)
            self.assertEqual(stats["square_pct"], 0.0)
            self.assertTrue(yp.exists())

    def test_ir_lowlight_augment(self):
        img = np.full((32, 32, 3), 200, dtype=np.uint8)
        img[:, :, 2] = 100
        out = stage1.apply_ir_lowlight_augment(img, np.random.default_rng(7), p_ir=1.0, p_dark=1.0)
        self.assertEqual(out.shape, (32, 32, 3))
        self.assertTrue(np.array_equal(out[:, :, 0], out[:, :, 1]))
        self.assertLess(float(out.mean()), float(img.mean()))


if __name__ == "__main__":
    unittest.main()
