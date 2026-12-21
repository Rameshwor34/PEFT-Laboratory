"""Render measured trade-offs from `peft-lab collect` CSV; never fabricate results."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
COLORS = {"full": "#4169e1", "lora": "#00a996", "qlora": "#d97526", "adapter": "#9866b5"}
def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures/tradeoffs"))
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"model", "method", "rank", "split_fingerprint", "gpu", "macro_f1", "train_seconds", "peak_reserved_bytes"}
    if not rows or not required.issubset(rows[0]):
        raise SystemExit("No completed runs or missing columns. Run peft-lab collect first.")
    groups = defaultdict(list)
    for row in rows:
        score = number(row["macro_f1"])
        if score is not None and 0 <= score <= 1:
            groups[(row["model"], row["split_fingerprint"], row["gpu"])].append(row)
    if not groups:
        raise SystemExit("No finite macro F1 values to plot.")
    fig, axes = plt.subplots(len(groups), 2, figsize=(12, 4.1 * len(groups)), squeeze=False)
    fig.patch.set_facecolor("#f5f8fc")
    seen = set()
    for idx, ((model, split, gpu), runs) in enumerate(sorted(groups.items())):
        for col, (field, scale, label) in enumerate([("train_seconds", 1, "Training time (s)"), ("peak_reserved_bytes", 1024**3, "Peak CUDA reserved (GiB)")]):
            ax = axes[idx, col]
            ax.set_facecolor("white")
            ax.grid(color="#dfe7ef", linewidth=0.8)
            ax.set_axisbelow(True)
            for row in runs:
                x, y = number(row[field]), number(row["macro_f1"])
                if x is None or x <= 0 or y is None:
                    continue
                method = row["method"]
                seen.add(method)
                ax.scatter(x / scale, y, s=75, color=COLORS.get(method, "#64748b"), edgecolor="white", linewidth=0.8, zorder=3)
                if method in ("lora", "qlora"):
                    ax.annotate("r" + row["rank"], (x / scale, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
            ax.set_xlabel(label)
            ax.set_ylabel("Test macro F1")
            ax.set_ylim(0, 1.03)
            ax.set_title(model.split("/")[-1] + " | split " + split[:10] + " | " + (gpu or "CPU"), fontsize=10)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS.get(m, "#64748b"), markeredgecolor="none", label=m, markersize=8) for m in sorted(seen)]
    if handles:
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.96), frameon=False)
    fig.suptitle("PEFT Laboratory | observed quality–efficiency trade-offs", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.5, 0.01, "Each point is one run; verify revisions and all conditions before comparison. CUDA memory is allocator-reserved, not board total.", ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".svg", ".png"):
        fig.savefig(args.out.with_suffix(ext), dpi=180, facecolor=fig.get_facecolor())
    print("Wrote", args.out.with_suffix(".svg"), "and", args.out.with_suffix(".png"))
if __name__ == "__main__":
    main()