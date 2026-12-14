"""Regression tests for release 6 selection, independent holdouts and sampling."""
import importlib.util
from pathlib import Path
import sys
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "PIL"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import release6
    from train_stage1 import balance_filtered_training
    sys.path.pop(0)


def image(uid, positive=False, split="train", pool="oid", **fields):
    boxes = [[0.5, 0.5, 0.2, 0.2]] if positive else []
    return dict(uid=uid, split=split, boxes=boxes, pool=pool, source="openimages",
                species="unspecified", **fields)


@unittest.skipUnless(AVAILABLE, "Install the dataset dependencies")
class Release6Tests(unittest.TestCase):
    def test_background_deficit_counts_training_only(self):
        old = [image("old", True), image("holdout", split="test")]
        pool = [image("new", True), image("other"), image("field", pool="farm"),
                image("livestock", pool="rural")]
        added, reserve = release6.balanced(old, pool)
        self.assertEqual([r["uid"] for r in added], ["new", "field", "livestock"])
        self.assertEqual([r["uid"] for r in reserve], ["other"])
        self.assertEqual(old[-1]["split"], "test")

    def test_never_repeat_images_to_meet_a_quota(self):
        with self.assertRaisesRegex(ValueError, "Need 2 backgrounds"):
            release6.balanced([image("old", True)], [image("new", True), image("a")])

    def test_old_labels_and_photo_accounts(self):
        train = image("t", True, reference="https://www.flickr.com/photos/Abc/41")
        old = [train, image("q", True, "valid")]
        meta = {}
        for i, user in enumerate(["abc", "other", "valid"]):
            key = str(i)
            old.append(dict(uid=key, key=key + ".jpg", source="intruder", split="test"))
            meta[key] = {"OriginalLandingURL": f"https://www.flickr.com/photos/{user}/23",
                         "Rotation": "90.0" if i == 1 else "0.0"}
        with self.assertRaisesRegex(ValueError, "Flickr account"):
            release6.check_accounts(old, meta)
        kept, removed = release6.audit_previous(old, meta, {"q": "non-target"})
        self.assertEqual(kept, [train, old[-1]])
        self.assertEqual([r["reason"] for r in removed],
                         ["non-target", "shared photographer", "rotation flag"])
        with self.assertRaisesRegex(ValueError, "Unknown baseline"):
            release6.audit_previous(old, meta, {"unknown": "non-target"})

    def test_filtered_subset_is_balanced_and_deterministic(self):
        pos = [image("a", True), image("local", True, region="Nepal", release=6)]
        pos[0]["species"] = "Macaca assamensis"
        pos += [image(f"r{i}", True, region="Regional", release=6) for i in range(7)]
        for r in pos[1:]:
            r["species"] = "Macaca mulatta"
        rows = pos + [image(f"n{i}") for i in range(10)]
        result = balance_filtered_training(rows)
        self.assertEqual(len(result), 10)
        self.assertEqual(sum(bool(r["boxes"]) for r in result), 5)
        self.assertIn(pos[1], result)
        self.assertEqual(result, balance_filtered_training(rows[::-1]))
        self.assertEqual(len({r["uid"] for r in result}), len(result))
        with self.assertRaises(ValueError):
            balance_filtered_training(pos)
