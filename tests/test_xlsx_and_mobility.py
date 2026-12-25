from pathlib import Path
import numpy as np
import pytest

from src.vec.mobility import BusMobility, load_bus_trace, load_bus_trace_with_xy
from src.vec.xlsx_reader import read_xlsx_rows

ROOT = Path(__file__).resolve().parent.parent


def test_read_xlsx_and_load_trace():
    xe1 = ROOT / "data/gps/xe1.xlsx"
    if not xe1.is_file():
        pytest.skip("requires the local GPS dataset")
    rows = read_xlsx_rows(xe1, max_rows=5)
    assert len(rows) == 5
    assert rows[0][9] == "min"
    assert rows[0][10] == "time"

    trace = load_bus_trace(xe1, max_points=500)
    assert trace.shape == (500, 2)
    assert np.isclose(trace[:, 1].min(), 0.0)


def test_horizon_keeps_boundary_point_without_freezing():
    xe1 = ROOT / "data/gps/xe1.xlsx"
    if not xe1.is_file():
        pytest.skip("requires the local GPS dataset")
    trace, xy = load_bus_trace_with_xy(xe1, max_points=500, horizon_s=4500.0)
    # Must include the first sample beyond 4500s so interpolation reaches 4500s smoothly
    assert trace[-1, 1] >= 4500.0
    assert xy is not None and xy.shape == (len(trace), 2)

    mob = BusMobility([trace], fallback_distance=99.0, coords_xy=[xy])
    d_late = mob.get_distance(0, 4490.0)
    assert d_late < 10.0  # interpolated from real GPS, not fallback_distance=99.0
    pos = mob.get_position(0, 4490.0)
    assert pos is not None and np.isfinite(pos[0]) and np.isfinite(pos[1])
    bounds = mob.get_bounds()
    assert bounds["has_xy"] is True
    assert bounds["max_x"] > bounds["min_x"]
    poly = mob.get_trajectory_xy(0, t_start=0.0, t_end=4500.0, max_points=20)
    assert 2 <= len(poly) <= 20


def test_mobility_linear_interpolation_and_fallback():
    trace = np.array([[1.0, 0.0], [3.0, 10.0], [2.0, 20.0]], dtype=np.float64)
    xy = np.array([[0.0, 0.0], [10.0, 20.0], [20.0, 10.0]], dtype=np.float64)
    mob = BusMobility([trace], fallback_distance=1.8, coords_xy=[xy])

    assert np.isclose(mob.get_distance(0, 0.0), 1.0)
    assert np.isclose(mob.get_distance(0, 5.0), 2.0)
    assert np.isclose(mob.get_distance(0, 10.0), 3.0)
    assert np.isclose(mob.get_distance(0, 15.0), 2.5)
    assert np.isclose(mob.get_distance(0, 25.0), 1.8)

    pos5 = mob.get_position(0, 5.0)
    assert pos5 is not None
    assert np.allclose(pos5, (5.0, 10.0))
