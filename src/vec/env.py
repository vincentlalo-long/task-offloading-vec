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

    State layout (paper order when BS is enabled, length 2n+4):
        [r_i, s_in_i, d_i, Q(F0), D(F1), Q(F1), ..., D(Fn), Q(Fn)]
    When ``include_bs=False``, ``Q(F0)`` is omitted (length 2n+3).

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
        self._slot_tasks = np.empty((0, 5), dtype=np.float64)
        self._task_ptr = 0
        self._records: list[dict[str, Any]] = []
        self._task_cache: dict[int, np.ndarray] = {}

    @property
    def total_slot_tasks(self) -> int:
        return int(len(self._slot_tasks))

    @property
    def records(self) -> list[dict[str, Any]]:
        return self._records

    @property
    def current_batch(self) -> np.ndarray:
        """View of unprocessed tasks arriving at the current timestamp."""
        if self._task_ptr >= len(self._slot_tasks):
            return self._slot_tasks[0:0]
        t_cur = self._slot_tasks[self._task_ptr, 0]
        end = self._task_ptr + 1
        n = len(self._slot_tasks)
        while end < n and self._slot_tasks[end, 0] == t_cur:
            end += 1
        return self._slot_tasks[self._task_ptr : end]

    @property
    def remaining(self) -> np.ndarray:
        """View of tasks arriving strictly after the current timestamp."""
        if self._task_ptr >= len(self._slot_tasks):
            return self._slot_tasks[0:0]
        t_cur = self._slot_tasks[self._task_ptr, 0]
        end = self._task_ptr + 1
        n = len(self._slot_tasks)
        while end < n and self._slot_tasks[end, 0] == t_cur:
            end += 1
        return self._slot_tasks[end:]

    def current_task(self) -> np.ndarray | None:
        if self._task_ptr >= len(self._slot_tasks):
            return None
        return self._slot_tasks[self._task_ptr]

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root_dir / p)

    def _load_slot_tasks(self, slot_idx: int) -> np.ndarray:
        if slot_idx in self._task_cache:
            return self._task_cache[slot_idx]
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
        return arr

    def set_slot_index(self, next_slot_idx: int) -> None:
        self.slot_idx = int(next_slot_idx) - 1

    def _set_distances(self, time_s: float) -> None:
        for v in range(self.config.num_vehicles):
            self.distances[v] = self.mobility.get_distance(v, time_s)

    def queue_local(self) -> float:
        return max(0.0, self.busy_local - self.time)

    def queue_vehicle(self, v: int) -> float:
        return max(0.0, float(self.busy_vehicles[v]) - self.time)

    # Internal aliases preserved for backward compatibility
    _queue_local = queue_local
    _queue_vehicle = queue_vehicle

    def _build_obs(self) -> np.ndarray:
        c = self.config
        obs = np.zeros(c.state_dim, dtype=np.float32)
        task = self.current_task()
        if task is not None:
            obs[0] = task[1]  # r_i (GC)
            obs[1] = task[2]  # s_in (MB)
            obs[2] = task[4]  # d_i (s)
        idx = 3
        if c.include_bs:
            obs[idx] = self.queue_local()
            idx += 1
        for v in range(c.num_vehicles):
            obs[idx + 2 * v] = self.distances[v]
            obs[idx + 2 * v + 1] = self.queue_vehicle(v)
        if c.normalize_state:
            obs[0] /= c.cpu_norm
            obs[1] /= c.size_norm
            obs[2] /= c.deadline_norm
            offset = 3
            if c.include_bs:
                obs[offset] /= c.queue_norm
                offset += 1
            for v in range(c.num_vehicles):
                obs[offset + 2 * v] /= c.dist_norm
                obs[offset + 2 * v + 1] /= c.queue_norm
        return obs

    def current_deadline(self) -> float:
        task = self.current_task()
        if task is None:
            return 0.0
        return float(task[4])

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

    def vehicle_rate(self, v: int) -> float:
        return self._rate(float(self.distances[v]))

    def vehicle_position(self, v: int) -> tuple[float, float] | None:
        return self.mobility.get_position(v, self.time)

    def _vehicle_plan(
        self,
        vehicle_idx: int,
        cpu_cycles: float,
        size_in: float,
        size_out: float,
        causal_estimate: bool = False,
    ) -> tuple[DelayBreakdown, float]:
        q_old = self.queue_vehicle(vehicle_idx)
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
        busy_rel = (
            finish_rel
            if self.config.queue_semantics == "busy_until"
            else (wait_q + exec_time)
        )
        bd = DelayBreakdown(
            tx_in=tx_in,
            wait_queue=wait_q,
            exec_time=exec_time,
            tx_out=tx_out,
            total_delay=total,
            new_queue=busy_rel,
        )
        return bd, self.time + busy_rel

    def _plan_action(
        self,
        action: int,
        task: np.ndarray,
        causal_estimate: bool = False,
    ) -> tuple[DelayBreakdown, float | None]:
        cpu_cycles = float(task[1])
        size_in, size_out = self._task_sizes_megabits(task)
        _, tier, v_idx = self.config.describe_action(action)
        if tier == "bs":
            q_old = self.queue_local()
            bd = compute_local_delay(cpu_cycles, q_old, self.config.f_local_ghz)
            return bd, self.time + bd.new_queue
        if tier == "vehicle":
            assert v_idx is not None
            return self._vehicle_plan(
                v_idx, cpu_cycles, size_in, size_out, causal_estimate=causal_estimate
            )
        bd = compute_cloud_delay(
            cpu_cycles=cpu_cycles,
            size_in=size_in,
            size_out=size_out,
            f_cloud=self.config.f_cloud_ghz,
            backhaul_mbps=self.config.backhaul_mbps,
        )
        return bd, None

    def reset(self, slot_idx: int | None = None, carry_queues: bool | None = None) -> np.ndarray:
        is_first = self.slot_idx == -1
        self.slot_idx = (self.slot_idx + 1) if slot_idx is None else int(slot_idx)
        carry = self.config.carry_queues_across_slots if carry_queues is None else bool(carry_queues)

        tasks = self._load_slot_tasks(self.slot_idx)
        t0 = float(tasks[0, 0])
        t_last_slot = float(tasks[-1, 0])

        # Prevent negative-time queue leakage if jumping backward to an earlier slot
        time_went_back = (not is_first) and (t0 < self.time)
        self._slot_tasks = tasks
        self._task_ptr = 0
        self._set_distances(t0)

        if is_first or not carry or time_went_back:
            self.busy_vehicles.fill(t0)
            self.busy_local = t0

        self.time = t0
        self.time_last = t_last_slot
        self._records = []
        return self._build_obs()

    def predict_delay(self, action: int) -> float:
        """Deterministic causal delay estimate for ``action`` using only current state."""
        task = self.current_task()
        if task is None:
            return 0.0
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action} for action_dim={self.config.action_dim}")
        bd, _ = self._plan_action(action, task, causal_estimate=True)
        return float(bd.total_delay)

    def estimate(self, action: int) -> float:
        return self.predict_delay(action)

    def inspect_candidates(self) -> list[dict[str, Any]]:
        """Return causal delay breakdowns for every action."""
        task = self.current_task()
        if task is None:
            return []
        deadline = float(task[4])
        out: list[dict[str, Any]] = []
        for action in range(self.config.action_dim):
            label, tier, v_idx = self.config.describe_action(action)
            bd, _ = self._plan_action(action, task, causal_estimate=True)
            tol = compute_tolerance(bd.total_delay, deadline)
            out.append(
                {
                    "action": action,
                    "label": label,
                    "tier": tier,
                    "vehicle_idx": v_idx,
                    "tx_in": float(bd.tx_in),
                    "wait_queue": float(bd.wait_queue),
                    "exec_time": float(bd.exec_time),
                    "tx_out": float(bd.tx_out),
                    "total_delay": float(bd.total_delay),
                    "tolerance": float(tol),
                    "dropped": bool(bd.total_delay > deadline),
                }
            )
        return out

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action} for action_dim={self.config.action_dim}")
        task = self.current_task()
        if task is None:
            raise RuntimeError("Episode already finished; call reset().")

        deadline = float(task[4])
        _, tier, v_idx = self.config.describe_action(action)
        bd, busy_until = self._plan_action(action, task, causal_estimate=False)

        if tier == "bs":
            assert busy_until is not None
            self.busy_local = busy_until
        elif tier == "vehicle":
            assert v_idx is not None and busy_until is not None
            self.busy_vehicles[v_idx] = busy_until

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

        self._task_ptr += 1
        done = self._task_ptr >= len(self._slot_tasks)
        if not done:
            t_next = float(self._slot_tasks[self._task_ptr, 0])
            if t_next != self.time:
                self.time = t_next
                self._set_distances(t_next)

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
