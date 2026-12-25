from bisect import bisect_left
from pathlib import Path
from typing import Any
import numpy as np
from .xlsx_reader import read_xlsx_rows


def load_bus_trace_with_xy(
    xlsx_path: str | Path,
    max_points: int = 500,
    horizon_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load (distance_km, normalized_time_s) and optional (x, y) coords from a bus GPS .xlsx.

    When ``horizon_s`` is given, keeps all points <= ``horizon_s`` plus the first
    point strictly after ``horizon_s`` (if present) so linear interpolation stays
    continuous across the entire ``[0, horizon_s]`` window instead of jumping early
    to ``fallback_distance``.
    """
    rows = read_xlsx_rows(xlsx_path, max_rows=max_points + 1)
    if len(rows) <= 1:
        raise ValueError(f"Empty GPS trace in {xlsx_path}")

    body = rows[1 : max_points + 1]
    data = np.array([[float(r[9]), float(r[10])] for r in body], dtype=np.float64)
    has_xy = all(len(r) > 8 and r[7] is not None and r[8] is not None for r in body)
    coords_xy = (
        np.array([[float(r[7]), float(r[8])] for r in body], dtype=np.float64)
        if has_xy
        else None
    )

    order = np.argsort(data[:, 1], kind="stable")
    data = data[order]
    if coords_xy is not None:
        coords_xy = coords_xy[order]

    data[:, 1] -= data[:, 1].min()
    if horizon_s is not None:
        h = float(horizon_s)
        within = int(np.sum(data[:, 1] <= h))
        # Include 1 boundary point beyond horizon_s so interpolation reaches horizon_s
        end_idx = min(len(data), within + 1) if within < len(data) else within
        if end_idx >= 2:
            data = data[:end_idx]
            if coords_xy is not None:
                coords_xy = coords_xy[:end_idx]
    return data, coords_xy


def load_bus_trace(
    xlsx_path: str | Path,
    max_points: int = 500,
    horizon_s: float | None = None,
) -> np.ndarray:
    """Load (distance_km, normalized_time_s) trace from a bus GPS .xlsx."""
    data, _ = load_bus_trace_with_xy(xlsx_path, max_points=max_points, horizon_s=horizon_s)
    return data


def generate_synthetic_trace_with_xy(
    rng: np.random.Generator,
    duration_s: float = 6000.0,
    dt_s: float = 30.0,
    min_dist: float = 0.1,
    max_dist: float = 2.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Periodic smooth synthetic distance trace with matching 2D coordinates (in km)."""
    times = np.arange(0.0, duration_s + dt_s, dt_s, dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    period = rng.uniform(600.0, 1400.0)
    bearing = rng.uniform(0.0, 2.0 * np.pi)
    mid = 0.5 * (min_dist + max_dist)
    amp = 0.5 * (max_dist - min_dist)
    theta = 2.0 * np.pi * times / period + phase
    dists = mid + amp * np.sin(theta)
    # Place smooth curved bus loop in 2D whose radial distance to AP at (0,0) equals dists
    angles = bearing + 0.65 * np.cos(theta)
    coords_xy = np.column_stack([dists * np.cos(angles), dists * np.sin(angles)])
    return np.column_stack([dists, times]), coords_xy


def generate_synthetic_trace(
    rng: np.random.Generator,
    duration_s: float = 6000.0,
    dt_s: float = 30.0,
    min_dist: float = 0.1,
    max_dist: float = 2.3,
) -> np.ndarray:
    """Periodic smooth synthetic distance trace matching the Rio bus range."""
    trace, _ = generate_synthetic_trace_with_xy(
        rng=rng,
        duration_s=duration_s,
        dt_s=dt_s,
        min_dist=min_dist,
        max_dist=max_dist,
    )
    return trace


class BusMobility:
    """Manages bus trajectories and linear time-interpolation of AP distance & 2D position."""

    def __init__(
        self,
        traces: list[np.ndarray],
        fallback_distance: float = 1.8,
        coords_xy: list[np.ndarray | None] | None = None,
    ):
        self.traces = traces
        self.fallback_distance = float(fallback_distance)
        self._times = [tr[:, 1] for tr in traces]
        if coords_xy is None:
            self.coords_xy: list[np.ndarray | None] = [None] * len(traces)
        else:
            if len(coords_xy) != len(traces):
                raise ValueError("coords_xy length must match traces length")
            self.coords_xy = list(coords_xy)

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
        coords_list: list[np.ndarray | None] = []
        for idx in range(1, num_vehicles + 1):
            fp = gps_path / f"xe{idx}.xlsx"
            if fp.exists():
                tr, xy = load_bus_trace_with_xy(fp, max_points=max_points, horizon_s=horizon_s)
                traces.append(tr)
                coords_list.append(xy)
            else:
                gen = rng if rng is not None else np.random.default_rng(idx)
                tr, xy = generate_synthetic_trace_with_xy(gen)
                traces.append(tr)
                coords_list.append(xy)
        return cls(traces=traces, fallback_distance=fallback_distance, coords_xy=coords_list)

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

    def get_position(self, vehicle_idx: int, time_s: float) -> tuple[float, float] | None:
        xy = self.coords_xy[vehicle_idx]
        if xy is None or len(xy) == 0:
            return None
        times = self._times[vehicle_idx]
        if time_s <= times[0]:
            return float(xy[0, 0]), float(xy[0, 1])
        if time_s >= times[-1]:
            return float(xy[-1, 0]), float(xy[-1, 1])
        j = int(bisect_left(times, time_s))
        if j < len(times) and times[j] == time_s:
            return float(xy[j, 0]), float(xy[j, 1])
        if j == 0:
            return float(xy[0, 0]), float(xy[0, 1])
        if j >= len(times):
            return float(xy[-1, 0]), float(xy[-1, 1])
        t_after = float(times[j])
        t_before = float(times[j - 1])
        span = t_after - t_before
        if span <= 0.0:
            return float(xy[j, 0]), float(xy[j, 1])
        w = (time_s - t_before) / span
        x = float(xy[j - 1, 0] + w * (xy[j, 0] - xy[j - 1, 0]))
        y = float(xy[j - 1, 1] + w * (xy[j, 1] - xy[j - 1, 1]))
        return x, y

    def get_bounds(self) -> dict[str, Any]:
        valid = [xy for xy in self.coords_xy if xy is not None and len(xy) > 0]
        if not valid:
            return {"has_xy": False, "min_x": 0.0, "max_x": 1.0, "min_y": 0.0, "max_y": 1.0}
        stacked = np.vstack(valid)
        return {
            "has_xy": True,
            "min_x": float(stacked[:, 0].min()),
            "max_x": float(stacked[:, 0].max()),
            "min_y": float(stacked[:, 1].min()),
            "max_y": float(stacked[:, 1].max()),
        }

    def get_trajectory_xy(
        self, vehicle_idx: int, t_start: float | None = None, t_end: float | None = None, max_points: int = 80
    ) -> list[list[float]]:
        xy = self.coords_xy[vehicle_idx]
        if xy is None or len(xy) == 0:
            return []
        times = self._times[vehicle_idx]
        if t_start is not None or t_end is not None:
            lo = -np.inf if t_start is None else float(t_start)
            hi = np.inf if t_end is None else float(t_end)
            mask = (times >= lo) & (times <= hi)
            sub = xy[mask]
            if len(sub) < 2:
                sub = xy
        else:
            sub = xy
        if len(sub) > max_points:
            idxs = np.linspace(0, len(sub) - 1, max_points, dtype=int)
            sub = sub[idxs]
        return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in sub]
