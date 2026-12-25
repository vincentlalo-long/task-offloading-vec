from pathlib import Path
import numpy as np
import pytest

from src.vec.config import SimulationConfig
from src.vec.env import VecEnv
from src.vec.mobility import BusMobility

ROOT = Path(__file__).resolve().parent.parent


def _make_dummy_env(carry_queues: bool = False, **cfg_kwargs) -> VecEnv:
    cfg = SimulationConfig(
        num_vehicles=2,
        include_cloud=True,
        tasks_per_slot=6,
        carry_queues_across_slots=carry_queues,
        normalize_state=False,
        **cfg_kwargs,
    )
    traces = [
        np.array([[1.0, 0.0], [1.0, 100.0]]),
        np.array([[2.0, 0.0], [2.0, 100.0]]),
    ]
    mob = BusMobility(traces)
    env = VecEnv(cfg, mobility=mob, root_dir=ROOT, seed=7)
    tasks = np.array(
        [
            [0.0, 0.5, 1.8, 0.018, 1.2],
            [0.0, 0.5, 1.5, 0.015, 1.2],
            [1.0, 0.6, 1.6, 0.016, 1.1],
        ],
        dtype=np.float64,
    )
    env._task_cache[0] = tasks
    return env


def test_obs_layout_fifo_and_queue_decay():
    env = _make_dummy_env()
    obs = env.reset(slot_idx=0)
    assert obs.shape == (8,)
    # Paper order: [r, s_in, d, Q0, D1, Q1, D2, Q2]
    assert np.isclose(obs[0], 0.5)
    assert np.isclose(obs[1], 1.8)  # FIFO keeps the first file row, not the smallest size
    assert np.isclose(obs[2], 1.2)
    assert np.isclose(obs[3], 0.0)
    assert np.isclose(obs[4], 1.0)
    assert np.isclose(obs[6], 2.0)

    obs1, reward1, done1, info1 = env.step(0)
    assert not done1
    assert np.isclose(info1["delay"], 0.125)
    assert np.isclose(reward1, 0.0)
    assert np.isclose(obs1[3], 0.125)
    assert np.isclose(obs1[1], 1.5)  # second task at t=0.0

    obs2, _, done2, info2 = env.step(0)
    assert not done2
    assert np.isclose(info2["delay"], 0.25)
    assert np.isclose(obs2[3], 0.0)  # advanced to t=1.0 and decayed by dt=1.0

    _, _, done3, info3 = env.step(3)
    assert done3
    assert info3["slot_metrics"].num_tasks == 3


def test_configured_single_slot_episode():
    cfg = SimulationConfig.from_yaml(ROOT / "configs/paper_5vs.yaml")
    env = VecEnv(cfg, root_dir=ROOT, seed=42)
    obs = env.reset(slot_idx=0)
    assert obs.shape == (14,)
    assert not np.any(np.isnan(obs))

    steps = 0
    done = False
    while not done:
        action = steps % cfg.action_dim
        obs, reward, done, info = env.step(action)
        assert not np.any(np.isnan(obs))
        assert np.isfinite(reward)
        steps += 1
    assert steps == 800
    assert info["slot_metrics"].num_tasks == 800


def test_predict_delay_is_causal_without_future_gps_peek():
    cfg = SimulationConfig(
        num_vehicles=1,
        include_cloud=False,
        tasks_per_slot=1,
        normalize_state=False,
    )
    traces = [np.array([[0.2, 0.0], [2.4, 0.5]])]
    env = VecEnv(cfg, mobility=BusMobility(traces), root_dir=ROOT, seed=7)
    env._task_cache[0] = np.array([[0.0, 0.5, 1.8, 0.2, 1.2]], dtype=np.float64)
    env.reset(slot_idx=0)

    pred = env.predict_delay(1)
    _, _, _, info = env.step(1)
    actual = info["delay"]
    assert actual > pred
    assert actual - pred > 1e-3


def test_reset_backward_slot_resets_queues():
    env = _make_dummy_env(carry_queues=True)
    env._task_cache[10] = np.array([[300.0, 0.5, 1.5, 0.015, 1.2]], dtype=np.float64)
    env.reset(slot_idx=10)
    env.step(0)
    assert env.busy_local > 300.0

    # Jumping backward to slot 0 must NOT leak the 300s busy_until timestamp
    obs0 = env.reset(slot_idx=0)
    assert np.isclose(env.queue_local(), 0.0)
    assert np.isclose(obs0[3], 0.0)


def test_ablation_tiers_and_heterogeneous_capacities():
    with pytest.raises(ValueError):
        SimulationConfig(include_bs=False, num_vehicles=0, include_cloud=False)

    # No BS + heterogeneous vehicles + Cloud
    cfg = SimulationConfig(
        include_bs=False,
        num_vehicles=2,
        include_cloud=True,
        vehicle_capacities=[1.0, 4.0],
        normalize_state=False,
    )
    assert cfg.state_dim == 7  # 3 task + 2*2 vehicles
    assert cfg.action_dim == 3  # F1(0), F2(1), Cloud(2)
    assert cfg.bs_action is None
    assert cfg.vehicle_action(0) == 0
    assert cfg.cloud_action == 2

    traces = [
        np.array([[1.0, 0.0], [1.0, 100.0]]),
        np.array([[1.0, 0.0], [1.0, 100.0]]),
    ]
    env = VecEnv(cfg, mobility=BusMobility(traces), root_dir=ROOT, seed=1)
    env._task_cache[0] = np.array([[0.0, 1.0, 1.5, 0.015, 1.2]], dtype=np.float64)
    obs = env.reset(slot_idx=0)
    assert obs.shape == (7,)
    cands = env.inspect_candidates()
    assert len(cands) == 3
    # F2 (4 GHz) must have 4x faster exec_time than F1 (1 GHz)
    assert np.isclose(cands[0]["exec_time"], 1.0)
    assert np.isclose(cands[1]["exec_time"], 0.25)

    # Zero vehicles (BS + Cloud only)
    cfg0 = SimulationConfig(include_bs=True, num_vehicles=0, include_cloud=True)
    assert cfg0.state_dim == 4
    assert cfg0.action_dim == 2
    env0 = VecEnv(cfg0, mobility=BusMobility([]), root_dir=ROOT, seed=1)
    env0._task_cache[0] = np.array([[0.0, 0.5, 1.5, 0.015, 1.2]], dtype=np.float64)
    obs0 = env0.reset(slot_idx=0)
    assert obs0.shape == (4,)
    _, _, done, _ = env0.step(1)  # Cloud
    assert done


def test_queue_semantics_cpu_backlog_vs_busy_until():
    # Large tx_in (slow rate via far distance) with q_old = 0 differentiates busy_until vs cpu_backlog
    env_busy = _make_dummy_env(queue_semantics="busy_until")
    env_back = _make_dummy_env(queue_semantics="cpu_backlog")
    env_busy.reset(slot_idx=0)
    env_back.reset(slot_idx=0)
    env_busy.step(2)  # vehicle 1 at 2.0 km
    env_back.step(2)
    # In busy_until, queue includes tx_in + exec_time; in cpu_backlog, only exec_time when q_old=0
    assert env_busy.queue_vehicle(1) > env_back.queue_vehicle(1)
