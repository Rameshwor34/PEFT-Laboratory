import unittest
from peft_lab.data import split_rows, normalize

class SmokeSubsetTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"instruction": f"{label} query {i}", "category": label} for label in ("A", "B") for i in range(40) for _ in range(2)]

    def test_group_limit_is_deterministic_and_disjoint(self):
        splits, manifest = split_rows(self.rows, 7, 2)
        self.assertEqual((splits, manifest), split_rows(self.rows, 7, 2))
        self.assertEqual(len(manifest), 12)
        self.assertEqual(set(manifest.values()), {"train", "validation", "test"})
        for rows in splits.values():
            for label in ("A", "B"):
                subset = [r for r in rows if r["label"] == label]
                self.assertEqual(len(subset), 4)
                self.assertEqual(len({normalize(r["text"]) for r in subset}), 2)
        _, full_manifest = split_rows(self.rows, 7)
        self.assertGreater(len(full_manifest), len(manifest))

    def test_invalid_limit(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                split_rows(self.rows, limit_per_label=value)
