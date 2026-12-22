import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def load_run(run_dir: Path) -> tuple[list[dict], dict]:
    with open(run_dir / "slot_metrics.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(run_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    return rows, summary


def mean_by_slot(rows: list[dict], phase: str) -> tuple[list[int], list[float]]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        if r["phase"] == phase:
            buckets[int(r["slot"])].append(float(r["mean_tolerance_ms"]))
    slots = sorted(buckets)
    means = [sum(buckets[s]) / len(buckets[s]) for s in slots]
    return slots, means


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot learning curves and test comparison.")
    parser.add_argument("--runs", nargs="+", required=True, help="Paths to run directories")
    parser.add_argument("--out", default="results/comparison.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    labels, test_means = [], []

    for run_str in args.runs:
        run_dir = Path(run_str) if Path(run_str).is_absolute() else (ROOT / run_str)
        rows, summary = load_run(run_dir)
        algo = summary["algo"].upper()
        labels.append(algo)
        test_means.append(summary["test_mean_tolerance_ms"])

        train_slots, train_means = mean_by_slot(rows, "train")
        if train_slots:
            axes[0].plot(train_slots, train_means, label=algo)
        test_slots, test_values = mean_by_slot(rows, "test")
        if test_slots:
            axes[1].plot(test_slots, test_values, marker="o", markersize=3, label=algo)

    axes[0].set_title("Training Curve")
    axes[0].set_xlabel("Train Slot")
    axes[0].set_ylabel("Mean Tolerance (ms)")
    axes[0].grid(alpha=0.3)
    if axes[0].lines:
        axes[0].legend()

    axes[1].set_title("Test Tolerance per Slot")
    axes[1].set_xlabel("Test Slot")
    axes[1].set_ylabel("Mean Tolerance (ms)")
    axes[1].grid(alpha=0.3)
    if axes[1].lines:
        axes[1].legend()

    colors = ["#4a5568", "#dd6b20", "#c53030", "#2b6cb0", "#2f855a", "#805ad5", "#d53f8c"]
    axes[2].bar(labels, test_means, color=[colors[i % len(colors)] for i in range(len(labels))])
    axes[2].set_title("Average Test Tolerance")
    axes[2].set_ylabel("Mean Tolerance (ms)")
    axes[2].grid(axis="y", alpha=0.3)

    out_path = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
