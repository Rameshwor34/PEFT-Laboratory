import sys
import types
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import yaml
except ModuleNotFoundError:
    sys.modules["yaml"] = types.ModuleType("yaml")
from peft_lab.data import split_rows, normalize, fingerprint
from peft_lab.config import validate

def rows():
    return [{"instruction": label + " question " + str(i), "category": label} for label in ("A", "B") for i in range(20)]

class SplitTests(unittest.TestCase):
    def test_determinism_and_no_leakage(self):
        data = rows() + [{"instruction": "  A   QUESTION 0 ", "category": "A"}]
        splits, manifest = split_rows(data, 42)
        _, reversed_manifest = split_rows(reversed(data), 42)
        self.assertEqual(manifest, reversed_manifest)
        self.assertEqual(fingerprint(manifest), fingerprint(reversed_manifest))
        keys = {k: {normalize(r["text"]) for r in v} for k, v in splits.items()}
        self.assertFalse(keys["train"] & keys["validation"])
        self.assertFalse(keys["train"] & keys["test"])
        self.assertFalse(keys["validation"] & keys["test"])
        self.assertEqual(sum(map(len, splits.values())), len(data))
    def test_conflicting_duplicates(self):
        data = rows() + [{"instruction": "a question 0", "category": "B"}]
        with self.assertRaises(ValueError):
            split_rows(data)
    def test_too_few_groups(self):
        with self.assertRaises(ValueError):
            split_rows(rows()[:2])
    def test_seed_changes_split(self):
        self.assertNotEqual(fingerprint(split_rows(rows(), 1)[1]), fingerprint(split_rows(rows(), 2)[1]))

class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = {"model": "Qwen/Qwen2.5-0.5B", "method": "lora"}
    def test_defaults(self):
        self.assertEqual(validate(self.base)["rank"], 16)
    def test_unknown_key(self):
        with self.assertRaises(ValueError): validate({**self.base, "typo": 1})
    def test_invalid_rank(self):
        with self.assertRaises(ValueError): validate({**self.base, "rank": 3})
    def test_invalid_method(self):
        with self.assertRaises(ValueError): validate({**self.base, "method": "other"})
    def test_invalid_batch(self):
        with self.assertRaises(ValueError): validate({**self.base, "batch_size": 0})

if __name__ == "__main__": unittest.main()
