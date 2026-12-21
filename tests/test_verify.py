import json
from pathlib import Path
import tempfile
import unittest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from peft_lab.config import validate
from peft_lab.verify import verify


class Verification(unittest.TestCase):
    def test_missing_or_changed_split(self):
        with tempfile.TemporaryDirectory() as root:
            configs = [{"method": m} for m in ("full", "adapter")]
            for i, config in enumerate(configs):
                run = Path(root)/str(i)
                run.mkdir()
                (run/"status.json").write_text('{"status":"completed"}')
                obj = dict(config=config, labels=["x"], dataset_fingerprint="a",
                           split_sizes={"test": 1}, split_fingerprint=str(i),
                           test=dict(accuracy=0, macro_f1=0), peak_cuda_allocated_bytes=1,
                           train_seconds_including_epoch_validation=1)
                (run/"results.json").write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    verify(root, configs)
            obj["split_fingerprint"] = "0"
            (run/"results.json").write_text(json.dumps(obj))
            verify(root, configs)

    def test_full_only(self):
        cfg = dict(method="full", model="Qwen/Qwen2.5-0.5B", precision="bf16", bf16_sgd=True)
        self.assertTrue(validate(cfg)["bf16_sgd"])
        for bad in (dict(method="adapter"), dict(precision="fp16"), dict(bf16_sgd=1)):
            with self.assertRaises(ValueError):
                validate(cfg | bad)
