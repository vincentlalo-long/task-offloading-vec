from pathlib import Path
import numpy as np
import pytest

from src.vec.mobility import BusMobility, load_bus_trace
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


def test_mobility_linear_interpolation_and_fallback():
    trace = np.array([[1.0, 0.0], [3.0, 10.0], [2.0, 20.0]], dtype=np.float64)
    mob = BusMobility([trace], fallback_distance=1.8)

    assert np.isclose(mob.get_distance(0, 0.0), 1.0)
    assert np.isclose(mob.get_distance(0, 5.0), 2.0)
    assert np.isclose(mob.get_distance(0, 10.0), 3.0)
    assert np.isclose(mob.get_distance(0, 15.0), 2.5)
    assert np.isclose(mob.get_distance(0, 25.0), 1.8)
