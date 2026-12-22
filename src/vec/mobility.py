from bisect import bisect_left
from pathlib import Path
import numpy as np
from .xlsx_reader import read_xlsx_rows


def load_bus_trace(
    xlsx_path: str | Path,
    max_points: int = 500,
    horizon_s: float | None = None,
) -> np.ndarray:
    """Load (distance_km, normalized_time_s) trace from a bus GPS .xlsx."""
    rows = read_xlsx_rows(xlsx_path, max_rows=max_points + 1)
    if len(rows) <= 1:
        raise ValueError(f"Empty GPS trace in {xlsx_path}")
    data = np.array(
        [[float(r[9]), float(r[10])] for r in rows[1:max_points + 1]],
        dtype=np.float64,
    )
    data = data[np.argsort(data[:, 1], kind="stable")]
    data[:, 1] -= data[:, 1].min()
    if horizon_s is not None:
        keep = data[:, 1] <= float(horizon_s)
        if keep.sum() >= 2:
            data = data[keep]
    return data


def generate_synthetic_trace(
    rng: np.random.Generator,
    duration_s: float = 6000.0,
    dt_s: float = 30.0,
    min_dist: float = 0.1,
    max_dist: float = 2.3,
) -> np.ndarray:
    """Periodic smooth synthetic distance trace matching the Rio bus range."""
    times = np.arange(0.0, duration_s + dt_s, dt_s, dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    period = rng.uniform(600.0, 1400.0)
    mid = 0.5 * (min_dist + max_dist)
    amp = 0.5 * (max_dist - min_dist)
    dists = mid + amp * np.sin(2.0 * np.pi * times / period + phase)
    return np.column_stack([dists, times])


class BusMobility:
    """Manages bus trajectories and linear time-interpolation of AP distance."""

    def __init__(self, traces: list[np.ndarray], fallback_distance: float = 1.8):
        self.traces = traces
        self.fallback_distance = float(fallback_distance)
        self._times = [tr[:, 1] for tr in traces]

    @classmethod
    def from_directory(
        cls,
        gps_dir: str | Path,
        num_vehicles: int,
        max_points: int = 500,
        fallback_distance: float = 1.8,
        rng: np.random.Generator | None = None,
        horizon_s: float | None = None,
    ) -> "BusMobility":
        gps_path = Path(gps_dir)
        traces: list[np.ndarray] = []
        for idx in range(1, num_vehicles + 1):
            fp = gps_path / f"xe{idx}.xlsx"
            if fp.exists():
                traces.append(load_bus_trace(fp, max_points=max_points, horizon_s=horizon_s))
            else:
                gen = rng if rng is not None else np.random.default_rng(idx)
                traces.append(generate_synthetic_trace(gen))
        return cls(traces=traces, fallback_distance=fallback_distance)

    def get_distance(self, vehicle_idx: int, time_s: float) -> float:
        data = self.traces[vehicle_idx]
        times = self._times[vehicle_idx]
        if time_s < times[0]:
            return float(data[0, 0])
        if time_s > times[-1]:
            return self.fallback_distance
        j = int(bisect_left(times, time_s))
        if j < len(times) and times[j] == time_s:
            return float(data[j, 0])
        if j == 0:
            return float(data[0, 0])
        if j >= len(times):
            return self.fallback_distance
        t_after, d_after = float(times[j]), float(data[j, 0])
        t_before, d_before = float(times[j - 1]), float(data[j - 1, 0])
        span = t_after - t_before
        if span <= 0.0:
            return d_after
        return (d_after * (time_s - t_before) + d_before * (t_after - time_s)) / span
