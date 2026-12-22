import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vec.data_loader import generate_synthetic_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic task pools matching Table I.")
    parser.add_argument("--tasks-per-slot", type=int, default=800)
    parser.add_argument("--num-slots", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / f"data/tasks/synth_{args.tasks_per_slot}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    for slot in range(args.num_slots):
        arr = generate_synthetic_tasks(slot, num_tasks=args.tasks_per_slot, rng=rng)
        with open(out_dir / f"datatask{slot}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for row in arr:
                writer.writerow(row.tolist())

    print(f"Generated {args.num_slots} slots ({args.tasks_per_slot} tasks/slot) in {out_dir}")


if __name__ == "__main__":
    main()
