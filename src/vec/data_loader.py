import csv
from pathlib import Path
import numpy as np


def load_task_slot(csv_path: str | Path) -> np.ndarray:
    """Load task CSV rows: (arrival, cpu_cycles, size_in_MB, size_out_MB, deadline)."""
    rows: list[list[float]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if len(row) < 5:
                raise ValueError(f"Expected 5 columns in {csv_path}, got {row}")
            rows.append([float(x) for x in row[:5]])
    if not rows:
        raise ValueError(f"Empty task file: {csv_path}")
    arr = np.asarray(rows, dtype=np.float64)
    return arr[np.argsort(arr[:, 0], kind="stable")]


def generate_synthetic_tasks(
    slot_idx: int,
    num_tasks: int = 800,
    slot_duration_s: float = 30.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate synthetic tasks matching Table I distributions."""
    gen = rng if rng is not None else np.random.default_rng(slot_idx)
    t_start = slot_idx * slot_duration_s
    t_end = (slot_idx + 1) * slot_duration_s
    arrivals = np.sort(gen.integers(int(t_start * 100), int(t_end * 100), size=num_tasks) / 100.0)
    cpu_cycles = gen.integers(500, 600, size=num_tasks) / 1000.0
    size_in = gen.integers(1500, 2000, size=num_tasks) / 1000.0
    size_out = gen.integers(15, 20, size=num_tasks) / 1000.0
    deadlines = 1.0 + gen.random(size=num_tasks) / 2.0
    return np.column_stack([arrivals, cpu_cycles, size_in, size_out, deadlines])
