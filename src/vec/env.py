from pathlib import Path
from typing import Any
import numpy as np

from src.rl.env import BaseEnv
from src.rl.spaces import Box, Discrete
from .channel import shannon_rate
from .compute import (
    DelayBreakdown,
    compute_cloud_delay,
    compute_local_delay,
    compute_reward,
    compute_tolerance,
)
from .config import SimulationConfig
from .data_loader import generate_synthetic_tasks, load_task_slot
from .metrics import summarize_slot
from .mobility import BusMobility
from .units import megabyte_to_megabit


class VecEnv(BaseEnv):
    """3-tier (BS - moving vehicles - cloud) VEC offloading simulator.

    State layout (paper order, length 2n+4):
        [r_i, s_in_i, d_i, Q(F0), D(F1), Q(F1), ..., D(Fn), Q(Fn)]

    Queues are tracked as an absolute ``busy_until`` timestamp per server, so
    the remaining backlog at an arrival time ``h`` is ``max(0, busy_until - h)``.
    Task CSV stores size_in in MB and size_out in MB (15-20 KB); both are
    converted to megabits before Eq. (1)-(11) are evaluated.
    """

    def __init__(
        self,
        config: SimulationConfig,
        mobility: BusMobility | None = None,
        root_dir: str | Path | None = None,
        seed: int | None = None,
    ):
        super().__init__(seed=seed if seed is not None else config.seed)
        self.config = config
        self.root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        self.action_space = Discrete(config.action_dim)
        self.observation_space = Box(-np.inf, np.inf, (config.state_dim,), dtype=np.float32)

        if mobility is not None:
            self.mobility = mobility
        else:
            gps_path = self._resolve_path(config.gps_dir)
            self.mobility = BusMobility.from_directory(
                gps_dir=gps_path,
                num_vehicles=config.num_vehicles,
                max_points=config.gps_max_points,
                fallback_distance=config.fallback_distance,
                rng=self.rng,
                horizon_s=config.gps_horizon_s,
            )

        self.slot_idx = -1
        self.time = 0.0
        self.time_last = 0.0
        self.distances = np.zeros(config.num_vehicles, dtype=np.float64)
        self.busy_vehicles = np.zeros(config.num_vehicles, dtype=np.float64)
        self.busy_local = 0.0
        self.remaining = np.empty((0, 5), dtype=np.float64)
        self.current_batch = np.empty((0, 5), dtype=np.float64)
        self._records: list[dict[str, Any]] = []
        self._task_cache: dict[int, np.ndarray] = {}

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root_dir / p)

    def _load_slot_tasks(self, slot_idx: int) -> np.ndarray:
        if slot_idx in self._task_cache:
            return self._task_cache[slot_idx].copy()
        task_dir = self._resolve_path(self.config.task_dir)
        fp = task_dir / f"datatask{slot_idx}.csv"
        if fp.exists():
            arr = load_task_slot(fp)
        else:
            arr = generate_synthetic_tasks(
                slot_idx=slot_idx,
                num_tasks=self.config.tasks_per_slot,
                rng=self.rng,
            )
        self._task_cache[slot_idx] = arr
        return arr.copy()

    def set_slot_index(self, next_slot_idx: int) -> None:
        self.slot_idx = int(next_slot_idx) - 1

    def _set_distances(self, time_s: float) -> None:
        for v in range(self.config.num_vehicles):
            self.distances[v] = self.mobility.get_distance(v, time_s)

    def _queue_local(self) -> float:
        return max(0.0, self.busy_local - self.time)

    def _queue_vehicle(self, v: int) -> float:
        return max(0.0, float(self.busy_vehicles[v]) - self.time)

    def _pop_next_batch(self) -> None:
        t_next = float(self.remaining[0, 0])
        mask = self.remaining[:, 0] == t_next
        self.current_batch = self.remaining[mask]
        self.remaining = self.remaining[~mask]
        self._set_distances(t_next)
        self.time = t_next

    def _build_obs(self) -> np.ndarray:
        obs = np.zeros(self.config.state_dim, dtype=np.float32)
        if len(self.current_batch) > 0:
            task = self.current_batch[0]
            obs[0] = task[1]  # r_i (GC)
            obs[1] = task[2]  # s_in (MB)
            obs[2] = task[4]  # d_i (s)
        obs[3] = self._queue_local()
        for v in range(self.config.num_vehicles):
            obs[4 + 2 * v] = self.distances[v]
            obs[5 + 2 * v] = self._queue_vehicle(v)
        if self.config.normalize_state:
            c = self.config
            obs[0] /= c.cpu_norm
            obs[1] /= c.size_norm
            obs[2] /= c.deadline_norm
            obs[3] /= c.queue_norm
            for v in range(c.num_vehicles):
                obs[4 + 2 * v] /= c.dist_norm
                obs[5 + 2 * v] /= c.queue_norm
        return obs

    def current_deadline(self) -> float:
        if len(self.current_batch) == 0:
            return 0.0
        return float(self.current_batch[0, 4])

    def _task_sizes_megabits(self, task: np.ndarray) -> tuple[float, float]:
        return megabyte_to_megabit(task[2]), megabyte_to_megabit(task[3])

    def _rate(self, distance: float) -> float:
        c = self.config
        return shannon_rate(
            distance=distance,
            bandwidth_mhz=c.bandwidth_mhz,
            tx_power_dbm=c.tx_power_dbm,
            noise_dbm=c.noise_dbm,
            path_loss_alpha=c.path_loss_alpha,
            interference_dbm=c.interference_dbm,
            distance_unit=c.distance_unit,
        )

    def _vehicle_plan(
        self,
        vehicle_idx: int,
        cpu_cycles: float,
        size_in: float,
        size_out: float,
        causal_estimate: bool = False,
    ) -> tuple[DelayBreakdown, float]:
        q_old = self._queue_vehicle(vehicle_idx)
        cur_dist = float(self.distances[vehicle_idx])
        rate_in = self._rate(cur_dist)
        tx_in = size_in / rate_in
        exec_time = cpu_cycles / self.config.vehicle_capacities[vehicle_idx]
        wait_q = max(0.0, q_old - tx_in)
        finish_rel = max(tx_in, q_old) + exec_time
        if causal_estimate:
            rate_out = rate_in
        else:
            t_query = (
                (q_old + self.time)
                if self.config.mobility_time_mode == "code"
                else (finish_rel + self.time)
            )
            rate_out = self._rate(self.mobility.get_distance(vehicle_idx, t_query))
        tx_out = size_out / rate_out
        total = finish_rel + tx_out
        bd = DelayBreakdown(
            tx_in=tx_in,
            wait_queue=wait_q,
            exec_time=exec_time,
            tx_out=tx_out,
            total_delay=total,
            new_queue=finish_rel,
        )
        return bd, self.time + finish_rel

    def reset(self, slot_idx: int | None = None, carry_queues: bool | None = None) -> np.ndarray:
        is_first = self.slot_idx == -1 and slot_idx is None
        self.slot_idx = (self.slot_idx + 1) if slot_idx is None else int(slot_idx)
        carry = self.config.carry_queues_across_slots if carry_queues is None else bool(carry_queues)

        tasks = self._load_slot_tasks(self.slot_idx)
        t0 = float(tasks[0, 0])
        t_last_slot = float(tasks[-1, 0])

        mask0 = tasks[:, 0] == t0
        self.current_batch = tasks[mask0]
        self.remaining = tasks[~mask0]
        self._set_distances(t0)

        if is_first or not carry:
            self.busy_vehicles.fill(t0)
            self.busy_local = t0

        self.time = t0
        self.time_last = t_last_slot
        self._records = []
        return self._build_obs()

    def predict_delay(self, action: int) -> float:
        """Deterministic delay estimate for ``action`` using only current state."""
        if len(self.current_batch) == 0:
            return 0.0
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action} for action_dim={self.config.action_dim}")
        task = self.current_batch[0]
        cpu_cycles = float(task[1])
        size_in, size_out = self._task_sizes_megabits(task)
        if action == 0:
            return float(self._queue_local() + cpu_cycles / self.config.f_local_ghz)
        if 1 <= action <= self.config.num_vehicles:
            bd, _ = self._vehicle_plan(
                action - 1, cpu_cycles, size_in, size_out, causal_estimate=True
            )
            return float(bd.total_delay)
        bd = compute_cloud_delay(
            cpu_cycles=cpu_cycles,
            size_in=size_in,
            size_out=size_out,
            f_cloud=self.config.f_cloud_ghz,
            backhaul_mbps=self.config.backhaul_mbps,
        )
        return float(bd.total_delay)

    def estimate(self, action: int) -> float:
        return self.predict_delay(action)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action} for action_dim={self.config.action_dim}")
        if len(self.current_batch) == 0:
            raise RuntimeError("Episode already finished; call reset().")

        task = self.current_batch[0]
        cpu_cycles = float(task[1])
        size_in, size_out = self._task_sizes_megabits(task)
        deadline = float(task[4])

        bd: DelayBreakdown
        if action == 0:
            q_old = self._queue_local()
            bd = compute_local_delay(cpu_cycles, q_old, self.config.f_local_ghz)
            self.busy_local = self.time + bd.total_delay
        elif 1 <= action <= self.config.num_vehicles:
            v = action - 1
            bd, busy_until = self._vehicle_plan(v, cpu_cycles, size_in, size_out)
            self.busy_vehicles[v] = busy_until
        else:
            bd = compute_cloud_delay(
                cpu_cycles=cpu_cycles,
                size_in=size_in,
                size_out=size_out,
                f_cloud=self.config.f_cloud_ghz,
                backhaul_mbps=self.config.backhaul_mbps,
            )

        tol = compute_tolerance(bd.total_delay, deadline)
        reward = compute_reward(bd.total_delay, deadline, mode=self.config.reward_mode)
        dropped = bd.total_delay > deadline

        self._records.append(
            {
                "action": int(action),
                "delay": bd.total_delay,
                "tolerance": tol,
                "dropped": dropped,
                "reward": reward,
                "deadline": deadline,
            }
        )

        self.current_batch = self.current_batch[1:]
        if len(self.current_batch) == 0 and len(self.remaining) > 0:
            self._pop_next_batch()

        done = len(self.current_batch) == 0 and len(self.remaining) == 0
        obs = self._build_obs()
        info: dict[str, Any] = {
            "delay": bd.total_delay,
            "tolerance": tol,
            "dropped": dropped,
            "tx_in": bd.tx_in,
            "wait_queue": bd.wait_queue,
            "exec_time": bd.exec_time,
            "tx_out": bd.tx_out,
            "deadline": deadline,
        }
        if done:
            info["slot_metrics"] = summarize_slot(self.slot_idx, self._records, self.config.action_dim)
        return obs, float(reward), done, info
