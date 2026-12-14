"""Checks for keeping related field photographs in the same partition."""
import importlib.util
from pathlib import Path
import sys
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "PIL"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from field_release import allocate
    sys.path.pop(0)


def photo(uid, group, contributor, license_code="cc-by", **extra):
    return dict(uid=uid, group=group, contributor=contributor, license=license_code, **extra)


@unittest.skipUnless(AVAILABLE, "Install the dataset dependencies")
class FieldReleaseTests(unittest.TestCase):
    def test_inherit_existing_groups(self):
        original = [photo("one", "obs1", "person", split="test")]
        extra = [photo("a", "obs2", "person"), photo("b", "obs2", "other")]
        kept, skipped = allocate(original, extra)
        self.assertEqual([r["split"] for r in kept], ["test", "test"])
        self.assertEqual(skipped, [])

    def test_restricted_material(self):
        original = [photo("one", "obs1", "person", split="valid")]
        extra = [photo("a", "obs2", "person", "cc-by-nc"),
                 photo("b", "obs3", "other", "CC BY-NC-SA 4.0")]
        kept, skipped = allocate(original, extra)
        self.assertEqual([(r["uid"], r["split"]) for r in kept], [("b", "research")])
        self.assertEqual([r["uid"] for r in skipped], ["a"])

    def test_do_not_bridge_baseline_splits(self):
        original = [photo("one", "obs1", "p", split="test"),
                    photo("two", "obs2", "q", split="train")]
        kept, skipped = allocate(original, [photo("x", "obs2", "p")])
        self.assertEqual(kept, [])
        self.assertEqual([r["uid"] for r in skipped], ["x"])
        self.assertEqual([r["split"] for r in original], ["test", "train"])

    def test_sequence_holdout(self):
        original = [photo("a", "obs1", "p", split="test", sequence="clip1")]
        kept, _ = allocate(original, [photo("b", "obs2", "q", sequence="clip1")])
        self.assertEqual(kept[0]["split"], "test")

    def test_site_holdout(self):
        original = [photo("a", "obs1", "p", split="train", site="Swayambhunath")]
        kept, skipped = allocate(
            original,
            [
                photo("b", "obs2", "q", site="Swayambhunath"),
                photo("c", "obs3", "r", license_code="cc-by-nc", site="Swayambhunath"),
            ],
        )
        self.assertEqual([(r["uid"], r["split"]) for r in kept], [("b", "train")])
        self.assertEqual([r["uid"] for r in skipped], ["c"])
