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
