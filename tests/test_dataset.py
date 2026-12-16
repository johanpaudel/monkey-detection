"""Unit tests for dataset geometry, 80:15:5 sampling, split isolation, and verification."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "PIL"))
if AVAILABLE:
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_dataset as vd
    sys.path.pop(0)


@unittest.skipUnless(AVAILABLE, "Install dataset dependencies (numpy, Pillow)")
class DatasetVerificationTests(unittest.TestCase):
    def _sample_rows(self) -> list[dict]:
        monkeys = [
            {
                "uid": f"m_{i}",
                "split": "train",
                "source": "observation",
                "license": "CC BY 4.0",
                "boxes": [[0.5, 0.5, 0.2, 0.2]],
                "sha256": f"msha{i}",
                "normal": i + 10,
                "mirror": i + 1000,
            }
            for i in range(16)
        ]
        hard = [
            {
                "uid": f"h_{i}",
                "split": "train",
                "source": "WCS",
                "license": "CDLA-Permissive-1.0",
                "boxes": [],
                "sha256": f"hsha{i}",
                "normal": i + 2000,
                "mirror": i + 3000,
            }
            for i in range(6)
        ]
        easy = [
            {
                "uid": f"e_{i}",
                "split": "train",
                "source": "crop",
                "license": "Other",
                "boxes": [],
                "sha256": f"esha{i}",
                "normal": i + 4000,
                "mirror": i + 5000,
            }
            for i in range(3)
        ]
        return monkeys + hard + easy

    def test_validate_boxes_and_duplicate_iou(self):
        vd.validate_boxes([[0.5, 0.5, 0.4, 0.4]])
        with self.assertRaises(ValueError):
            vd.validate_boxes([[0.05, 0.5, 0.2, 0.2]])
        with self.assertRaises(ValueError):
            vd.validate_boxes([[0.5, 0.5, 0.0, 0.2]])

        rows = [
            {
                "uid": "dup_box",
                "split": "valid",
                "source": "observation",
                "license": "CC BY 4.0",
                "boxes": [[0.5, 0.5, 0.2, 0.2], [0.505, 0.5, 0.2, 0.2]],
            }
        ]
        with self.assertRaisesRegex(ValueError, "overlapping boxes"):
            vd.validate_manifest(rows, check_train_ratio=False)

    def test_80_15_5_sampling_quotas_and_determinism(self):
        rows = self._sample_rows()
        first = vd.sample_80_15_5(rows)
        second = vd.sample_80_15_5(list(reversed(rows)))
        self.assertEqual([r["uid"] for r in first], [r["uid"] for r in second])
        self.assertEqual(len(first), 20)
        self.assertEqual(sum(vd.background_category(r) == "monkey" for r in first), 16)
        self.assertEqual(sum(vd.background_category(r) == "hard" for r in first), 3)
        self.assertEqual(sum(vd.background_category(r) == "easy" for r in first), 1)
        vd.validate_manifest(first, check_train_ratio=True)

    def test_background_difficulty_categories(self):
        easy = {"uid": "oi1", "source": "openimages", "context": "distractor_house+porch", "boxes": []}
        hard = {"uid": "oi2", "source": "openimages", "context": "distractor_dog+person", "boxes": []}
        urban_easy = {"uid": "ue1", "source": "wikimedia", "context": "easy_rooftop", "boxes": []}
        urban_hard = {"uid": "uh1", "source": "observation", "context": "hard_goat", "boxes": []}
        self.assertEqual(vd.background_category(easy), "easy")
        self.assertEqual(vd.background_category(hard), "hard")
        self.assertEqual(vd.background_category(urban_easy), "easy")
        self.assertEqual(vd.background_category(urban_hard), "hard")

    def test_rejects_split_leakage_and_restricted_holdouts(self):
        base = {
            "uid": "a",
            "split": "train",
            "source": "observation",
            "contributor": "alice",
            "license": "CC BY 4.0",
            "boxes": [[0.5, 0.5, 0.2, 0.2]],
        }
        leak = {
            "uid": "b",
            "split": "valid",
            "source": "observation",
            "contributor": "alice",
            "license": "CC BY 4.0",
            "boxes": [[0.5, 0.5, 0.2, 0.2]],
        }
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            vd.validate_manifest([base, leak], check_train_ratio=False)

        nc_eval = {
            "uid": "c",
            "split": "test",
            "source": "PriMAT",
            "license": "CC BY-NC-SA 4.0",
            "boxes": [[0.5, 0.5, 0.2, 0.2]],
        }
        with self.assertRaisesRegex(ValueError, "Noncommercial"):
            vd.validate_manifest([nc_eval], check_train_ratio=False)

        draft_eval = {
            "uid": "d",
            "split": "valid",
            "source": "observation",
            "annotation": "draft",
            "license": "CC BY 4.0",
            "boxes": [[0.5, 0.5, 0.2, 0.2]],
        }
        with self.assertRaisesRegex(ValueError, "Draft annotation"):
            vd.validate_manifest([draft_eval], check_train_ratio=False)

    def test_end_to_end_verify_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in vd.SPLITS:
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
            (root / "data.yaml").write_text(vd.EXPECTED_DATA_YAML, encoding="utf-8")

            records = []
            specs = [
                ("train", "t_m1", "observation", "CC BY 4.0", [[0.5, 0.5, 0.2, 0.2]], (30, 60, 90)),
                ("train", "t_m2", "observation", "CC BY 4.0", [[0.4, 0.4, 0.2, 0.2]], (120, 40, 20)),
                ("train", "t_m3", "observation", "CC BY 4.0", [[0.6, 0.6, 0.2, 0.2]], (10, 180, 100)),
                ("train", "t_m4", "PriMAT", "CC BY-NC-SA 4.0", [[0.3, 0.5, 0.2, 0.2]], (200, 120, 40)),
                ("train", "t_bg1", "WCS", "CDLA-Permissive-1.0", [], (15, 15, 15)),
                ("valid", "v_m1", "observation", "CC BY 4.0", [[0.5, 0.5, 0.2, 0.2]], (80, 140, 210)),
                ("test", "x_m1", "intruder", "ODbL", [], (240, 200, 160)),
            ]
            # Use gradient + unique corner pixel offsets so each synthetic dHash is distinct.
            for idx, (split, uid, source, lic, boxes, color) in enumerate(specs):
                img_path = root / split / "images" / f"{uid}.jpg"
                im = Image.new("RGB", (64, 64), color)
                px = im.load()
                for y in range(64):
                    for x in range(64):
                        val = (x * (idx + 1) + y * (idx + 3)) % 256
                        px[x, y] = ((color[0] + val) % 256, (color[1] + val * 2) % 256, (color[2] + val * 3) % 256)
                im.save(img_path, "JPEG", quality=95)
                lbl_path = root / split / "labels" / f"{uid}.txt"
                lbl_path.write_text("".join("0 " + " ".join(f"{v:.9f}" for v in b) + "\n" for b in boxes), encoding="utf-8")
                meta = vd.fingerprint(img_path)
                meta.update({"uid": uid, "split": split, "source": source, "license": lic, "boxes": boxes})
                records.append(meta)

            (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            result = vd.verify_dataset(root, workers=2)
            self.assertEqual(result["total"], 7)
            self.assertEqual(result["train_mix"], {"monkey": 4, "hard": 1, "easy": 0})


if __name__ == "__main__":
    unittest.main()
