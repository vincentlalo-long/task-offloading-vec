from pathlib import Path
import numpy as np

from src.vec.config import SimulationConfig
from src.vec.env import VecEnv
from src.vec.mobility import BusMobility

ROOT = Path(__file__).resolve().parent.parent


def _make_dummy_env(carry_queues: bool = False) -> VecEnv:
    cfg = SimulationConfig(
        num_vehicles=2,
        include_cloud=True,
        tasks_per_slot=6,
        carry_queues_across_slots=carry_queues,
        normalize_state=False,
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


def test_real_dataset_single_slot_episode():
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
    # Vehicle moves sharply away from 0.2 km at t=0 to 2.4 km at t=0.5s
    traces = [np.array([[0.2, 0.0], [2.4, 0.5]])]
    env = VecEnv(cfg, mobility=BusMobility(traces), root_dir=ROOT, seed=7)
    env._task_cache[0] = np.array([[0.0, 0.5, 1.8, 0.2, 1.2]], dtype=np.float64)
    env.reset(slot_idx=0)

    pred = env.predict_delay(1)
    _, _, _, info = env.step(1)
    actual = info["delay"]
    # Causal estimate uses current distance (0.2 km -> fast return), whereas
    # actual step uses future distance at completion (~2.4 km -> slower return).
    assert actual > pred
    assert actual - pred > 1e-3
