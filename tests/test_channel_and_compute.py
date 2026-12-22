import math

from src.vec.channel import shannon_rate
from src.vec.compute import (
    compute_cloud_delay,
    compute_local_delay,
    compute_reward,
    compute_tolerance,
    compute_vehicle_delay,
)
from src.vec.units import dbm_to_watt, km_to_m


def test_shannon_rate_formula_and_monotonicity():
    expected = 20.0 * math.log2(
        1.0
        + dbm_to_watt(46.0) * km_to_m(1.0) ** (-4.0) / dbm_to_watt(-100.0)
    )
    r1 = shannon_rate(distance=1.0, distance_unit="km")
    assert math.isclose(r1, expected, rel_tol=1e-9)
    assert r1 > shannon_rate(distance=1.5)
    assert shannon_rate(distance=1.5) > shannon_rate(distance=2.0)
    assert r1 > 100.0


def test_compute_delays_and_reward():
    loc = compute_local_delay(cpu_cycles=0.55, q_local=0.2, f_local=4.0)
    assert math.isclose(loc.exec_time, 0.1375)
    assert math.isclose(loc.total_delay, 0.3375)
    assert math.isclose(loc.new_queue, 0.3375)

    veh = compute_vehicle_delay(
        cpu_cycles=0.6,
        size_in=1.8,
        size_out=0.018,
        q_vehicle=0.1,
        f_vehicle=2.0,
        rate_in=9.0,
        rate_out=9.0,
        queue_semantics="cpu_backlog",
    )
    assert math.isclose(veh.tx_in, 0.2)
    assert math.isclose(veh.wait_queue, 0.0)
    assert math.isclose(veh.exec_time, 0.3)
    assert math.isclose(veh.new_queue, 0.3)
    assert math.isclose(veh.total_delay, 0.502)

    busy = compute_vehicle_delay(
        cpu_cycles=0.6,
        size_in=1.8,
        size_out=0.018,
        q_vehicle=0.5,
        f_vehicle=2.0,
        rate_in=9.0,
        rate_out=9.0,
        queue_semantics="busy_until",
    )
    assert math.isclose(busy.wait_queue, 0.3)
    assert math.isclose(busy.new_queue, 0.8)
    assert math.isclose(busy.total_delay, 0.802)

    backlog = compute_vehicle_delay(
        cpu_cycles=0.6,
        size_in=1.8,
        size_out=0.018,
        q_vehicle=0.5,
        f_vehicle=2.0,
        rate_in=9.0,
        rate_out=9.0,
        queue_semantics="cpu_backlog",
    )
    assert math.isclose(backlog.new_queue, 0.6)

    cld = compute_cloud_delay(cpu_cycles=0.6, size_in=1.8, size_out=0.018, f_cloud=4.0, backhaul_mbps=1.0)
    assert math.isclose(cld.total_delay, 1.818 + 0.15)

    assert math.isclose(compute_tolerance(1.5, 1.2), 0.3)
    assert math.isclose(compute_tolerance(1.0, 1.2), 0.0)
    assert math.isclose(compute_reward(1.5, 1.2, mode="negative_tolerance"), -0.3)
    assert math.isclose(compute_reward(1.0, 1.2, mode="negative_tolerance"), 0.0)
    assert math.isclose(compute_reward(1.5, 1.2, mode="tolerance"), 0.3)
