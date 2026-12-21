import sys
import tempfile
import types
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import yaml
except ModuleNotFoundError:
    sys.modules["yaml"] = types.ModuleType("yaml")
from peft_lab.config import validate

class LocalSourceTests(unittest.TestCase):
    def test_existing_directory_and_invalid_sources(self):
        base = {"model": "Qwen/Qwen2.5-0.5B", "method": "lora"}
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(validate({**base, "model_source": d})["model_source"], d)
            with self.assertRaises(ValueError):
                validate({**base, "model_source": str(Path(d) / "missing")})
        with self.assertRaises(ValueError):
            validate({**base, "model_source": 123})

if __name__ == "__main__":
    unittest.main()
