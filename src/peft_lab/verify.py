"""Check every cell of a declared suite before exporting comparable results."""
import argparse
import json
import math
from pathlib import Path
from .cli import collect, expand_suite


def canonical(config):
    # Paths vary across machines. Revisions and all training settings must match.
    return json.dumps({k: v for k, v in config.items() if k not in ("model_source", "output_root")}, sort_keys=True)


def verify(root, expected):
    missing = {canonical(c) for c in expected}
    if not expected or len(missing) != len(expected):
        raise ValueError("empty suite or duplicate configuration")
    splits = set()
    for path in sorted(Path(root).glob("*/results.json")):
        if json.loads(path.with_name("status.json").read_text())["status"] != "completed":
            raise ValueError("incomplete experiment")
        result = json.loads(path.read_text(encoding="utf8"))
        key = canonical(result["config"])
        if key not in missing:
            raise ValueError("unexpected or duplicate run")
        missing.remove(key)
        splits.add((result["split_fingerprint"], result["dataset_fingerprint"],
                    tuple(result["labels"]), tuple(sorted(result["split_sizes"].items()))))
        for field in ("accuracy", "macro_f1"):
            if not 0 <= result["test"][field] <= 1:
                raise ValueError("invalid test metric")
        for field in ("peak_cuda_allocated_bytes", "train_seconds_including_epoch_validation"):
            if not math.isfinite(result[field]) or result[field] <= 0:
                raise ValueError("missing measurement")
    if missing or len(splits) != 1:
        raise ValueError("missing cells or inconsistent split")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite")
    p.add_argument("runs")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output")
    verify(a.runs, expand_suite(a.suite))
    collect(a.runs, a.out)


if __name__ == "__main__":
    main()
