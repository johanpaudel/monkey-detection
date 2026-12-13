"""Small synthetic checks for dataset conversion and split safeguards."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "PIL"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_dataset as build
    import unify
    from prepare_dataset import rect
    sys.path.pop(0)


@unittest.skipUnless(AVAILABLE, "Install the optional dataset dependencies")
class DatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "rotations.json").write_text('{"legacy_item": [42]}')
        change = patch.object(build, "WORK", root)
        change.start()
        self.addCleanup(change.stop)

    def test_rectangle(self):
        self.assertEqual(rect(0, 20, 100, 60, 200, 80), [.25, .5, .5, .5])

    def test_rotated_duplicate_across_sources(self):
        rows = [
            dict(source="intruder", uid="a", key="a.jpg", normal=42, mirror=43),
            dict(source="legacy", uid="legacy_item", key="b.jpg", normal=65535, mirror=65535),
        ]
        self.assertEqual(len(build.components(rows)), 1)

    def test_conflicting_labels_stay_out_of_all_splits(self):
        rows = [dict(source="small", status="eligible", uid=f"small_000{i}", key=f"{i}.jpg",
                     normal=123, mirror=321, contrast=20, boxes=boxes)
                for i, boxes in enumerate([[], [[.5, .5, .2, .2]]])]
        build.select(rows)
        self.assertTrue(all(r["status"] == "conflicting_labels" and "split" not in r for r in rows))

    def test_related_originals_group_even_with_different_hashes(self):
        rows = [dict(source="legacy", uid=str(i), key=f"abc.rf.{i}.jpg", normal=h, mirror=h)
                for i, h in enumerate([1, 65535])]
        self.assertEqual(len(build.components(rows)), 1)

    def test_grid_and_yolo_bounds(self):
        self.assertEqual(unify.grid([[0, 0, 200, 150]], (200, 150)), [[.5, .5, 1, 1]])
        for bad in ([0, 0, 201, 150], [3, 2, 3, 20], [11, 12, 10, 20]):
            with self.assertRaises(ValueError):
                unify.grid([bad], (200, 150))

    def test_matching_contributors_and_sites_are_held_out(self):
        rows = [dict(group=str(i), source="observation", contributor="u", split=s)
                for i,s in enumerate(("train","research"))]
        rows += [dict(group="wcs:1", source="WCS", split=s) for s in ("train","test")]
        unify.partition(rows)
        self.assertEqual([r["split"] for r in rows], ["research","research","test","test"])

    def test_noncommercial_and_missing_photo_labels_rejected(self):
        row = dict(uid="abc", source="observation", group="test", split="train",
                   boxes=[[.5,.5,1,1]], license="CC BY-NC-SA 4.0")
        with self.assertRaises(ValueError):
            unify.validate([row])
        with self.assertRaises(ValueError):
            unify.validate([{**row, "split":"research", "boxes":[]}])

    def test_mirrored_near_match_excluded(self):
        rows = [dict(uid="left", normal=1, mirror=65535, sha256="a"),
                dict(uid="right", normal=65534, mirror=30, sha256="b")]
        kept, removed = unify.dedup([{**r, "split":"train"} for r in rows])
        self.assertEqual([r["uid"] for r in kept], ["left"])
        self.assertEqual(removed[0]["match"], "left")
