import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vec.data_loader import load_task_slot
from src.vec.mobility import load_bus_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect GPS traces and task pools.")
    parser.add_argument("--gps-dir", default="data/gps")
    parser.add_argument("--task-dir", default="data/tasks/data800")
    parser.add_argument("--num-vehicles", type=int, default=5)
    parser.add_argument("--num-slots", type=int, default=150)
    parser.add_argument("--out-dir", default="results/data_check")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gps_stats = {}
    traces = []
    for i in range(1, args.num_vehicles + 1):
        tr = load_bus_trace(ROOT / args.gps_dir / f"xe{i}.xlsx", max_points=500)
        traces.append(tr)
        gps_stats[f"xe{i}"] = {
            "points": int(len(tr)),
            "t_max_s": float(tr[:, 1].max()),
            "dist_min": float(tr[:, 0].min()),
            "dist_max": float(tr[:, 0].max()),
            "dist_mean": float(tr[:, 0].mean()),
        }

    all_tasks = []
    for s in range(args.num_slots):
        fp = ROOT / args.task_dir / f"datatask{s}.csv"
        if fp.exists():
            all_tasks.append(load_task_slot(fp))
    tasks = np.vstack(all_tasks)

    task_stats = {
        "slots_loaded": len(all_tasks),
        "total_tasks": int(len(tasks)),
        "cpu_min_gc": float(tasks[:, 1].min()),
        "cpu_max_gc": float(tasks[:, 1].max()),
        "size_in_min_mb": float(tasks[:, 2].min()),
        "size_in_max_mb": float(tasks[:, 2].max()),
        "size_out_min_mb": float(tasks[:, 3].min()),
        "size_out_max_mb": float(tasks[:, 3].max()),
        "deadline_min_s": float(tasks[:, 4].min()),
        "deadline_max_s": float(tasks[:, 4].max()),
    }

    report = {"gps": gps_stats, "tasks": task_stats}
    with open(out_dir / "data_stats.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    for idx, tr in enumerate(traces):
        mask = tr[:, 1] <= 4500.0
        ax.plot(tr[mask, 1], tr[mask, 0], label=f"Bus {idx + 1}", linewidth=1.2)
    ax.set_title("Bus Distance to Nearest AP (first 4500s)")
    ax.set_xlabel("Normalized time (s)")
    ax.set_ylabel("Distance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    axes[0, 1].hist(tasks[:, 1], bins=25, color="#2b6cb0", edgecolor="white")
    axes[0, 1].set_title("Task CPU Cycles (Gigacycles)")
    axes[0, 1].set_xlabel("r_i (GC)")

    axes[1, 0].hist(tasks[:, 2], bins=25, color="#2f855a", edgecolor="white")
    axes[1, 0].set_title("Task Input Size (MB)")
    axes[1, 0].set_xlabel("s_in (Mb)")

    axes[1, 1].hist(tasks[:, 4], bins=25, color="#c05621", edgecolor="white")
    axes[1, 1].set_title("Task Soft Deadline (s)")
    axes[1, 1].set_xlabel("d_i (s)")

    plt.tight_layout()
    plt.savefig(out_dir / "data_inspection.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
