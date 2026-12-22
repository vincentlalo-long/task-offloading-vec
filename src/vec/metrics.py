from dataclasses import dataclass
import numpy as np


@dataclass
class SlotMetrics:
    slot: int
    num_tasks: int
    mean_tolerance_ms: float
    p95_tolerance_ms: float
    max_tolerance_ms: float
    mean_delay_ms: float
    drop_rate: float
    mean_reward: float
    offload_counts: list[int]
    offload_shares: list[float]


def summarize_records(records: list[dict], action_dim: int) -> dict:
    n = len(records)
    if n == 0:
        return {
            "num_tasks": 0,
            "mean_tolerance_ms": 0.0,
            "p95_tolerance_ms": 0.0,
            "max_tolerance_ms": 0.0,
            "mean_delay_ms": 0.0,
            "drop_rate": 0.0,
            "mean_reward": 0.0,
            "offload_counts": [0] * action_dim,
            "offload_shares": [0.0] * action_dim,
        }
    tols_ms = np.array([r["tolerance"] * 1000.0 for r in records], dtype=np.float64)
    delays_ms = np.array([r["delay"] * 1000.0 for r in records], dtype=np.float64)
    drops = np.array([1.0 if r["dropped"] else 0.0 for r in records], dtype=np.float64)
    rewards = np.array([r["reward"] for r in records], dtype=np.float64)
    counts = [0] * action_dim
    for r in records:
        counts[int(r["action"])] += 1
    return {
        "num_tasks": n,
        "mean_tolerance_ms": float(np.mean(tols_ms)),
        "p95_tolerance_ms": float(np.percentile(tols_ms, 95)),
        "max_tolerance_ms": float(np.max(tols_ms)),
        "mean_delay_ms": float(np.mean(delays_ms)),
        "drop_rate": float(np.mean(drops)),
        "mean_reward": float(np.mean(rewards)),
        "offload_counts": counts,
        "offload_shares": [c / n for c in counts],
    }


def summarize_slot(slot: int, records: list[dict], action_dim: int) -> SlotMetrics:
    agg = summarize_records(records, action_dim)
    return SlotMetrics(
        slot=slot,
        num_tasks=agg["num_tasks"],
        mean_tolerance_ms=agg["mean_tolerance_ms"],
        p95_tolerance_ms=agg["p95_tolerance_ms"],
        max_tolerance_ms=agg["max_tolerance_ms"],
        mean_delay_ms=agg["mean_delay_ms"],
        drop_rate=agg["drop_rate"],
        mean_reward=agg["mean_reward"],
        offload_counts=agg["offload_counts"],
        offload_shares=agg["offload_shares"],
    )
