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

    def test_crop_raiding_species_proportion_balance(self):
        rows = []
        for i in range(6):
            rows.append(dict(uid=f"a_{i}", split="train", source="observation",
                             species="Macaca assamensis", boxes=[[.5, .5, .2, .2]]))
        for i in range(5):
            rows.append(dict(uid=f"rw_{i}", split="train", source="observation",
                             species="Macaca mulatta", boxes=[[.5, .5, .2, .2]]))
        for i in range(50):
            rows.append(dict(uid=f"zc_{i}", split="train", source="ZooC",
                             species="Macaca mulatta", boxes=[[.5, .5, .3, .3]]))
        for i in range(8):
            rows.append(dict(uid=f"l_{i}", split="train", source="observation", contributor=f"c{i}",
                             species="Semnopithecus schistaceus", boxes=[[.5, .5, .2, .2]]))
        rows.append(dict(uid="t_l", split="test", source="observation",
                         species="Semnopithecus schistaceus", boxes=[[.5, .5, .2, .2]]))
        kept, dropped = unify.balance_species(rows)
        props = unify.species_proportions([r for r in kept if r["split"] == "train"])
        self.assertEqual(props["assamese"], 6)
        self.assertEqual(props["rhesus"], 23)
        self.assertEqual(props["langur"], 2)
        self.assertTrue(any(r["uid"] == "t_l" for r in kept))
        self.assertEqual(len(dropped), 32 + 6)

    def test_dedup_boxes_and_site_isolation_validation(self):
        deduped = unify.dedup_boxes(
            [[0.3890, 0.6093, 0.1882, 0.4218], [0.3888, 0.6106, 0.1885, 0.4244]],
            iou_threshold=0.85,
        )
        self.assertEqual(len(deduped), 1)
        kept_two = unify.dedup_boxes(
            [[0.4641, 0.5283, 0.6709, 0.9434], [0.4989, 0.6085, 0.5802, 0.7830]],
            iou_threshold=0.85,
        )
        self.assertEqual(len(kept_two), 2)

        with self.assertRaisesRegex(ValueError, "Duplicate overlapping boxes"):
            unify.validate([dict(
                uid="dup1", source="observation", group="g1", split="valid",
                license="CC BY 4.0",
                boxes=[[0.4, 0.5, 0.2, 0.3], [0.401, 0.501, 0.2, 0.3]],
            )])

        with self.assertRaisesRegex(ValueError, "site crosses partitions"):
            unify.validate([
                dict(uid="s1", source="wikimedia", group="g1", site="Swayambhunath", split="train",
                     license="CC BY 4.0", boxes=[[0.5, 0.5, 0.2, 0.2]]),
                dict(uid="s2", source="wikimedia", group="g2", site="Swayambhunath", split="valid",
                     license="CC BY 4.0", boxes=[[0.5, 0.5, 0.2, 0.2]]),
            ])

    def test_balance_species_retains_semnopithecus_hector(self):
        rows = [
            dict(uid=f"a_{i}", split="train", source="observation", species="Macaca assamensis", boxes=[[0.5, 0.5, 0.2, 0.2]])
            for i in range(18)
        ] + [
            dict(uid=f"s_{i}", split="train", source="observation", contributor=f"cs{i}",
                 species="Semnopithecus schistaceus", boxes=[[0.5, 0.5, 0.2, 0.2]])
            for i in range(10)
        ] + [
            dict(uid=f"h_{i}", split="train", source="observation", contributor=f"ch{i}",
                 species="Semnopithecus hector", boxes=[[0.5, 0.5, 0.2, 0.2]])
            for i in range(4)
        ]
        kept, _ = unify.balance_species(rows)
        hector_kept = [r for r in kept if r["species"] == "Semnopithecus hector"]
        schist_kept = [r for r in kept if r["species"] == "Semnopithecus schistaceus"]
        self.assertGreaterEqual(len(hector_kept), 1)
        self.assertGreaterEqual(len(schist_kept), 1)
        self.assertEqual(len(hector_kept) + len(schist_kept), 6)
