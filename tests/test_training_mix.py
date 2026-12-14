"""Checks for the training view over the full release inventory."""
import sys
from collections import Counter
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import training_mix as mix
sys.path.pop(0)


def row(index, source="field", positive=False):
    return dict(uid=str(index), source=source, context="distractor_dog",
                split="train", license="cc-by", boxes=[[.5, .5, .2, .2]] if positive else [])


class TrainingMixTests(unittest.TestCase):
    def setUp(self):
        self.rows = ([row(i, positive=True) for i in range(16)] +
                     [row(i, "openimages") for i in range(16, 25)] +
                     [row(i) for i in range(25, 30)])

    def test_ratio_and_reproducibility(self):
        selected = mix.sample(self.rows)
        self.assertEqual(Counter(map(mix.category, selected)), {"monkey": 16, "hard": 3, "easy": 1})
        self.assertEqual(selected, mix.sample(reversed(self.rows)))
        self.assertEqual(len({r["uid"] for r in selected}), 20)

    def test_holdouts_do_not_enter_list(self):
        original = mix.training_text(self.rows)
        for split in ("valid", "test", "research"):
            self.assertEqual(mix.training_text(self.rows + [dict(row(51), split=split)]), original)
        self.assertTrue(all(p.startswith("./train/images/") for p in original.splitlines()))

    def test_reject_invalid_inputs(self):
        for extra in (row(0), dict(row(51), license="cc-by-nc"), row(52, "unknown")):
            with self.assertRaises(ValueError):
                mix.sample(self.rows + [extra])
        with self.assertRaisesRegex(ValueError, "easy"):
            mix.sample(self.rows[:25])
