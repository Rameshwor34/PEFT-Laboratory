"""Command line interface and YAML experiment manager."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import yaml
from .config import load_config, validate

def expand_suite(path):
    with Path(path).open(encoding="utf-8") as f:
        suite = yaml.safe_load(f)
    if not isinstance(suite, dict) or set(suite) != {"base", "experiments"}:
        raise ValueError("Suite needs only base and experiments")
    if not isinstance(suite["base"], dict) or not isinstance(suite["experiments"], list) or not suite["experiments"]:
        raise ValueError("Invalid suite structure")
    return [validate({**suite["base"], **item}) for item in suite["experiments"]]

def collect(root, destination):
    rows = []
    for path in sorted(Path(root).glob("*/results.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        c = obj["config"]
        rows.append({"run": path.parent.name, "model": c["model"], "method": c["method"], "rank": c["rank"], "seed": c["seed"], "split_fingerprint": obj["split_fingerprint"], "accuracy": obj["test"]["accuracy"], "macro_f1": obj["test"]["macro_f1"], "train_seconds": obj["train_seconds_including_epoch_validation"], "peak_allocated_bytes": obj["peak_cuda_allocated_bytes"], "peak_reserved_bytes": obj["peak_cuda_reserved_bytes"], "trainable_parameters": obj["parameters"]["trainable_parameters"], "gpu": obj["gpu"]})
    fields = ["run", "model", "method", "rank", "seed", "split_fingerprint", "accuracy", "macro_f1", "train_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "trainable_parameters", "gpu"]
    with Path(destination).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Collected", len(rows), "completed runs into", destination)

def main():
    parser = argparse.ArgumentParser(description="PEFT routing experiment laboratory")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="Run one YAML config")
    one.add_argument("config")
    suite = sub.add_parser("suite", help="Run a YAML suite in isolated processes")
    suite.add_argument("config")
    suite.add_argument("--dry-run", action="store_true")
    col = sub.add_parser("collect", help="Summarize completed runs")
    col.add_argument("root")
    col.add_argument("destination")
    parsed = parser.parse_args()
    if parsed.command == "collect":
        collect(parsed.root, parsed.destination)
    elif parsed.command == "run":
        from .run import run
        run(load_config(parsed.config))
    else:
        configs = expand_suite(parsed.config)
        if parsed.dry_run:
            print(yaml.safe_dump(configs, sort_keys=False))
            return
        failures = 0
        with tempfile.TemporaryDirectory() as tmp:
            for i, cfg in enumerate(configs):
                path = Path(tmp) / (str(i) + ".yaml")
                path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                print("Experiment", i + 1, "of", len(configs), cfg["model"], cfg["method"], cfg["rank"], flush=True)
                result = subprocess.run([sys.executable, "-m", "peft_lab.cli", "run", str(path)], check=False)
                failures += result.returncode != 0
        if failures:
            print(failures, "experiments failed; inspect status.json")
            raise SystemExit(1)

if __name__ == "__main__":
    main()
