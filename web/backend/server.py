from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
from typing import Any, Literal
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
import torch

from src.agents import AODAIAgent, DQNAgent, RandomAgent, ShortestLatencyAgent, ShortestToleranceAgent
from src.vec import SimulationConfig, VecEnv

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = ROOT / "configs" / "paper_5vs.yaml"
FRONTEND_DIST = ROOT / "web" / "frontend" / "dist"

RL_POLICIES = ("dqn", "d3qn", "aodai")
ALLOWED_POLICIES = ("manual", "random", "sl", "st", *RL_POLICIES)
PolicyName = Literal["manual", "random", "sl", "st", "dqn", "d3qn", "aodai"]


class ScenarioFields(BaseModel):
    slot: int = Field(default=120, ge=0, le=199)
    seed: int = Field(default=42, ge=0, le=100000)
    include_bs: bool = True
    num_vehicles: int = Field(default=5, ge=0, le=7)
    include_cloud: bool = True
    backhaul_mbps: float = Field(default=9.2, gt=0.5, le=200.0)
    f_local_ghz: float = Field(default=4.0, gt=0.2, le=50.0)
    f_vehicle_ghz: float = Field(default=2.0, gt=0.2, le=50.0)
    vehicle_capacities: list[float] | None = None


class SessionCreateRequest(ScenarioFields):
    policy: PolicyName = "aodai"
    model_seed: int | None = None


class CompareCreateRequest(ScenarioFields):
    left_policy: PolicyName = "aodai"
    left_model_seed: int | None = None
    right_policy: PolicyName = "sl"
    right_model_seed: int | None = None


class PolicyUpdateRequest(BaseModel):
    policy: PolicyName
    model_seed: int | None = None


class StepRequest(BaseModel):
    action: int | None = None
    count: int = Field(default=1, ge=1, le=2000)
    run_all: bool = False


class CompareStepRequest(BaseModel):
    count: int = Field(default=1, ge=1, le=2000)
    run_all: bool = False


def _discover_checkpoints() -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {algo: [] for algo in RL_POLICIES}
    for algo in RL_POLICIES:
        base = ROOT / "results" / f"{algo}_multi"
        if not base.exists():
            continue
        summary_by_seed: dict[int, dict[str, Any]] = {}
        summary_file = base / "summary.json"
        if summary_file.exists():
            try:
                raw = json.loads(summary_file.read_text(encoding="utf-8"))
                for item in raw.get("per_seed", []):
                    summary_by_seed[int(item["seed"])] = item
            except Exception:
                pass
        for seed_dir in sorted(base.glob("seed*")):
            ckpt = seed_dir / "q_net.pt"
            if not ckpt.exists():
                continue
            try:
                seed_num = int(seed_dir.name.replace("seed", ""))
            except ValueError:
                continue
            metrics = summary_by_seed.get(seed_num, {})
            found[algo].append(
                {
                    "seed": seed_num,
                    "path": str(ckpt.relative_to(ROOT)),
                    "test_mean_tolerance_ms": metrics.get("test_mean_tolerance_ms"),
                    "test_drop_rate": metrics.get("test_drop_rate"),
                }
            )
        found[algo].sort(
            key=lambda x: (
                x["test_mean_tolerance_ms"] is None,
                x["test_mean_tolerance_ms"] if x["test_mean_tolerance_ms"] is not None else 1e9,
            )
        )
    return found


def _checkpoint_dims(ckpt_path: Path) -> tuple[int, int] | None:
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if "net.0.weight" in sd and "net.4.weight" in sd:
        return int(sd["net.0.weight"].shape[1]), int(sd["net.4.weight"].shape[0])
    if "feature.0.weight" in sd and "advantage.weight" in sd:
        return int(sd["feature.0.weight"].shape[1]), int(sd["advantage.weight"].shape[0])
    return None


def _downsample_series(series: list[dict[str, Any]], max_points: int = 160) -> list[dict[str, Any]]:
    n = len(series)
    if n <= max_points:
        return series
    idxs = np.linspace(0, n - 1, max_points, dtype=int)
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(series[ii])
    return out


class SimSession:
    def __init__(self, session_id: str, req: SessionCreateRequest):
        self.session_id = session_id
        self.lock = threading.Lock()
        self.slot = int(req.slot)
        self.policy: PolicyName = req.policy
        self.seed = int(req.seed)
        self.model_seed = req.model_seed

        base_cfg = SimulationConfig.from_yaml(DEFAULT_CONFIG_PATH)
        num_v = int(req.num_vehicles)
        if req.vehicle_capacities is not None:
            if len(req.vehicle_capacities) != num_v:
                raise HTTPException(
                    status_code=400,
                    detail=f"vehicle_capacities length ({len(req.vehicle_capacities)}) must match num_vehicles ({num_v})",
                )
            if any(c <= 0 for c in req.vehicle_capacities):
                raise HTTPException(status_code=400, detail="vehicle_capacities must be strictly positive")
            v_caps = [float(c) for c in req.vehicle_capacities]
        else:
            v_caps = [float(req.f_vehicle_ghz)] * num_v

        try:
            self.cfg = replace(
                base_cfg,
                include_bs=bool(req.include_bs),
                num_vehicles=num_v,
                include_cloud=bool(req.include_cloud),
                f_local_ghz=float(req.f_local_ghz),
                f_vehicle_ghz=float(req.f_vehicle_ghz),
                vehicle_capacities=v_caps,
                backhaul_mbps=float(req.backhaul_mbps),
                seed=self.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        self.env = VecEnv(self.cfg, root_dir=ROOT, seed=self.seed)
        self.obs = self.env.reset(slot_idx=self.slot, carry_queues=False)
        self.done = False
        self.step_index = 0
        self.last_step: dict[str, Any] | None = None
        self.log: list[dict[str, Any]] = []
        self.series: list[dict[str, Any]] = []
        self._cum_tol_ms: float = 0.0
        self.model_info: dict[str, Any] = {"loaded": False, "warning": None, "checkpoint": None}
        self.agent = self._build_policy_agent(self.policy, self.model_seed)

        self.mobility_bounds = self.env.mobility.get_bounds()
        t_start = float(self.env.time) - 180.0
        t_end = float(self.env.time_last) + 180.0
        self.vehicle_routes: list[list[list[float]]] = [
            self.env.mobility.get_trajectory_xy(v, t_start=t_start, t_end=t_end, max_points=50)
            for v in range(self.cfg.num_vehicles)
        ]
        self.vehicle_trails: list[list[list[float]]] = [[] for _ in range(self.cfg.num_vehicles)]
        self._record_positions()

    def _record_positions(self) -> None:
        for v in range(self.cfg.num_vehicles):
            pos = self.env.vehicle_position(v)
            if pos is None:
                continue
            pt = [round(pos[0], 4), round(pos[1], 4)]
            trail = self.vehicle_trails[v]
            if not trail or abs(trail[-1][0] - pt[0]) + abs(trail[-1][1] - pt[1]) > 1e-4:
                trail.append(pt)
                if len(trail) > 40:
                    trail.pop(0)

    def _build_policy_agent(self, policy: PolicyName, model_seed: int | None):
        self.model_info = {"loaded": False, "warning": None, "checkpoint": None}
        if policy == "manual":
            return None
        if policy == "random":
            return RandomAgent(self.cfg.state_dim, self.cfg.action_dim, seed=self.seed)
        if policy == "sl":
            return ShortestLatencyAgent(self.env, self.cfg.state_dim, self.cfg.action_dim, seed=self.seed)
        if policy == "st":
            return ShortestToleranceAgent(self.env, self.cfg.state_dim, self.cfg.action_dim, seed=self.seed)

        ckpts = _discover_checkpoints().get(policy, [])
        chosen = None
        if model_seed is not None:
            for c in ckpts:
                if c["seed"] == model_seed:
                    chosen = c
                    break
        if chosen is None and ckpts:
            chosen = ckpts[0]

        if policy == "aodai":
            agent = AODAIAgent(
                state_dim=self.cfg.state_dim,
                action_dim=self.cfg.action_dim,
                seed=self.seed,
                device="cpu",
            )
        else:
            agent = DQNAgent(
                state_dim=self.cfg.state_dim,
                action_dim=self.cfg.action_dim,
                seed=self.seed,
                device="cpu",
                double=(policy == "d3qn"),
                dueling=(policy == "d3qn"),
            )
        agent.set_eval(True)

        if chosen is None:
            self.model_info["warning"] = (
                f"Không tìm thấy checkpoint đã huấn luyện cho {policy.upper()}; đang dùng trọng số khởi tạo."
            )
            return agent

        ckpt_path = ROOT / chosen["path"]
        dims = _checkpoint_dims(ckpt_path)
        if dims != (self.cfg.state_dim, self.cfg.action_dim):
            self.model_info["warning"] = (
                f"Checkpoint {policy.upper()} huấn luyện cho state={dims[0] if dims else '?'}, "
                f"action={dims[1] if dims else '?'}, không khớp cấu hình hiện tại "
                f"(state={self.cfg.state_dim}, action={self.cfg.action_dim}). "
                f"Hãy đặt BS + 5 xe + Cloud để dùng trọng số đã học, hoặc chuyển sang SL/ST."
            )
            return agent

        agent.load(ckpt_path)
        agent.set_eval(True)
        self.model_info = {
            "loaded": True,
            "warning": None,
            "checkpoint": chosen["path"],
            "seed": chosen["seed"],
            "test_mean_tolerance_ms": chosen.get("test_mean_tolerance_ms"),
        }
        return agent

    def set_policy(
        self,
        policy: PolicyName,
        model_seed: int | None = None,
    ) -> None:
        self.policy = policy
        self.model_seed = model_seed
        self.agent = self._build_policy_agent(policy, model_seed)

    def _q_values(self) -> list[float] | None:
        if not isinstance(self.agent, DQNAgent) or self.done:
            return None
        with torch.no_grad():
            s_t = torch.as_tensor(self.obs, dtype=torch.float32, device=self.agent.device).unsqueeze(0)
            q = self.agent.q_net(s_t).squeeze(0).cpu().numpy()
        return [float(x) for x in q]

    def _recommended_action(
        self,
        raw_cands: list[dict[str, Any]],
        q_vals: list[float] | None,
    ) -> int | None:
        if self.done or self.policy == "manual" or not raw_cands:
            return None
        actions = [c["action"] for c in raw_cands]
        if self.policy in RL_POLICIES and q_vals is not None:
            return max(actions, key=lambda a: q_vals[a])
        if self.policy == "sl":
            return min(actions, key=lambda a: raw_cands[a]["total_delay"])
        if self.policy == "st":
            return min(actions, key=lambda a: raw_cands[a]["tolerance"])
        return None  # random is stochastic; chosen on step

    def _candidates(self) -> tuple[list[dict[str, Any]], int | None]:
        if self.done:
            return [], None
        raw = self.env.inspect_candidates()
        if not raw:
            return [], None
        q_vals = self._q_values()
        rec = self._recommended_action(raw, q_vals)

        cands: list[dict[str, Any]] = []
        for item in raw:
            a = item["action"]
            cands.append(
                {
                    "action": a,
                    "label": item["label"],
                    "tier": item["tier"],
                    "tx_in_ms": round(item["tx_in"] * 1000.0, 2),
                    "wait_queue_ms": round(item["wait_queue"] * 1000.0, 2),
                    "exec_ms": round(item["exec_time"] * 1000.0, 2),
                    "tx_out_ms": round(item["tx_out"] * 1000.0, 2),
                    "total_delay_ms": round(item["total_delay"] * 1000.0, 2),
                    "tolerance_ms": round(item["tolerance"] * 1000.0, 2),
                    "dropped": bool(item["dropped"]),
                    "q_value": round(q_vals[a], 4) if q_vals is not None else None,
                    "recommended": rec == a,
                }
            )
        return cands, rec

    def _kpis(self) -> dict[str, Any]:
        records = self.env.records
        n = len(records)
        counts = np.zeros(self.cfg.action_dim, dtype=np.int64)
        if n == 0:
            shares = [
                {
                    "action": a,
                    "label": self.cfg.describe_action(a)[0],
                    "tier": self.cfg.describe_action(a)[1],
                    "count": 0,
                    "share": 0.0,
                }
                for a in range(self.cfg.action_dim)
            ]
            return {
                "processed": 0,
                "mean_tolerance_ms": 0.0,
                "p95_tolerance_ms": 0.0,
                "max_tolerance_ms": 0.0,
                "mean_delay_ms": 0.0,
                "drop_rate": 0.0,
                "offload_shares": shares,
            }

        tols = np.array([r["tolerance"] for r in records], dtype=np.float64) * 1000.0
        delays = np.array([r["delay"] for r in records], dtype=np.float64) * 1000.0
        drops = np.array([1.0 if r["dropped"] else 0.0 for r in records], dtype=np.float64)
        for r in records:
            counts[int(r["action"])] += 1

        shares = [
            {
                "action": a,
                "label": self.cfg.describe_action(a)[0],
                "tier": self.cfg.describe_action(a)[1],
                "count": int(counts[a]),
                "share": round(float(counts[a] / n), 4),
            }
            for a in range(self.cfg.action_dim)
        ]
        return {
            "processed": n,
            "mean_tolerance_ms": round(float(tols.mean()), 2),
            "p95_tolerance_ms": round(float(np.percentile(tols, 95)), 2),
            "max_tolerance_ms": round(float(tols.max()), 2),
            "mean_delay_ms": round(float(delays.mean()), 2),
            "drop_rate": round(float(drops.mean()), 4),
            "offload_shares": shares,
        }

    def step_once(self, explicit_action: int | None = None) -> dict[str, Any] | None:
        if self.done:
            return None
        if explicit_action is not None:
            if not (0 <= explicit_action < self.cfg.action_dim):
                raise HTTPException(
                    status_code=400,
                    detail=f"Action {explicit_action} out of range [0, {self.cfg.action_dim - 1}]",
                )
            action = int(explicit_action)
        else:
            if self.policy == "manual" or self.agent is None:
                raise HTTPException(
                    status_code=400,
                    detail="Manual policy requires an explicit action (click a target node or table row).",
                )
            action = int(self.agent.select_action(self.obs))

        cur_task = self.env.current_task()
        assert cur_task is not None
        task = cur_task.copy()
        t_now = float(self.env.time)
        next_obs, _reward, done, info = self.env.step(action)
        self.obs = next_obs
        self.done = bool(done)
        self.step_index += 1
        self._record_positions()

        label, tier, _ = self.cfg.describe_action(action)
        tol_ms = float(info["tolerance"]) * 1000.0
        delay_ms = float(info["delay"]) * 1000.0
        self._cum_tol_ms += tol_ms

        entry = {
            "step": self.step_index,
            "time_s": round(t_now, 3),
            "cpu_gc": round(float(task[1]), 3),
            "size_in_mb": round(float(task[2]), 3),
            "deadline_s": round(float(task[4]), 3),
            "action": action,
            "label": label,
            "tier": tier,
            "tx_in_ms": round(float(info["tx_in"]) * 1000.0, 2),
            "wait_queue_ms": round(float(info["wait_queue"]) * 1000.0, 2),
            "exec_ms": round(float(info["exec_time"]) * 1000.0, 2),
            "tx_out_ms": round(float(info["tx_out"]) * 1000.0, 2),
            "total_delay_ms": round(delay_ms, 2),
            "tolerance_ms": round(tol_ms, 2),
            "dropped": bool(info["dropped"]),
        }
        self.last_step = entry
        self.log.append(entry)

        veh_qs = [self.env.queue_vehicle(v) for v in range(self.cfg.num_vehicles)]
        self.series.append(
            {
                "step": self.step_index,
                "time_s": round(t_now, 2),
                "cum_mean_tol_ms": round(self._cum_tol_ms / self.step_index, 2),
                "step_tol_ms": round(tol_ms, 2),
                "step_delay_ms": round(delay_ms, 2),
                "bs_queue_s": round(self.env.queue_local(), 3) if self.cfg.include_bs else 0.0,
                "avg_veh_queue_s": round(float(np.mean(veh_qs)), 3) if veh_qs else 0.0,
                "max_veh_queue_s": round(float(max(veh_qs)), 3) if veh_qs else 0.0,
            }
        )
        return entry

    def snapshot(self) -> dict[str, Any]:
        cands, rec = self._candidates()
        current_task = None
        cur_t = self.env.current_task()
        if not self.done and cur_t is not None:
            current_task = {
                "arrival_s": round(float(cur_t[0]), 3),
                "cpu_gc": round(float(cur_t[1]), 3),
                "size_in_mb": round(float(cur_t[2]), 3),
                "size_out_kb": round(float(cur_t[3]) * 1000.0, 2),
                "deadline_s": round(float(cur_t[4]), 3),
            }

        vehicles = []
        for v in range(self.cfg.num_vehicles):
            dist = float(self.env.distances[v])
            rate = float(self.env.vehicle_rate(v))
            pos = self.env.vehicle_position(v)
            vehicles.append(
                {
                    "index": v,
                    "id": f"F{v + 1}",
                    "action": self.cfg.vehicle_action(v),
                    "cpu_ghz": self.cfg.vehicle_capacities[v],
                    "distance_km": round(dist, 3),
                    "rate_mbps": round(rate, 1),
                    "queue_s": round(self.env.queue_vehicle(v), 3),
                    "x": round(pos[0], 4) if pos is not None else None,
                    "y": round(pos[1], 4) if pos is not None else None,
                    "route_xy": self.vehicle_routes[v],
                    "trail_xy": self.vehicle_trails[v],
                }
            )

        bs = {
            "id": "BS (F0)",
            "action": self.cfg.bs_action,
            "cpu_ghz": self.cfg.f_local_ghz,
            "queue_s": round(self.env.queue_local(), 3) if self.cfg.include_bs else 0.0,
            "enabled": self.cfg.include_bs,
        }

        cloud = {
            "id": "Cloud",
            "action": self.cfg.cloud_action,
            "cpu_ghz": self.cfg.f_cloud_ghz,
            "backhaul_mbps": self.cfg.backhaul_mbps,
            "enabled": self.cfg.include_cloud,
        }

        return {
            "session_id": self.session_id,
            "config": {
                "slot": self.slot,
                "policy": self.policy,
                "seed": self.seed,
                "include_bs": self.cfg.include_bs,
                "num_vehicles": self.cfg.num_vehicles,
                "include_cloud": self.cfg.include_cloud,
                "backhaul_mbps": self.cfg.backhaul_mbps,
                "f_local_ghz": self.cfg.f_local_ghz,
                "f_vehicle_ghz": self.cfg.f_vehicle_ghz,
                "vehicle_capacities": list(self.cfg.vehicle_capacities),
                "f_cloud_ghz": self.cfg.f_cloud_ghz,
                "tasks_per_slot": self.env.total_slot_tasks,
                "action_dim": self.cfg.action_dim,
            },
            "model_info": self.model_info,
            "step_index": self.step_index,
            "total_tasks": self.env.total_slot_tasks,
            "done": self.done,
            "time_s": round(float(self.env.time), 3),
            "current_task": current_task,
            "bs": bs,
            "cloud": cloud,
            "vehicles": vehicles,
            "mobility_bounds": self.mobility_bounds,
            "candidates": cands,
            "recommended_action": rec,
            "last_step": self.last_step,
            "kpis": self._kpis(),
            "series": _downsample_series(self.series),
            "recent_log": list(reversed(self.log[-60:])),
        }


class CompareSession:
    """Runs two policies side-by-side on identical slot & scenario config."""

    def __init__(self, compare_id: str, req: CompareCreateRequest):
        if req.left_policy == "manual" or req.right_policy == "manual":
            raise HTTPException(
                status_code=400,
                detail="Chế độ so sánh song song không dùng 'manual'; hãy chọn 2 thuật toán tự động.",
            )
        self.compare_id = compare_id
        self.lock = threading.Lock()
        shared = req.model_dump(
            include={
                "slot",
                "seed",
                "include_bs",
                "num_vehicles",
                "include_cloud",
                "backhaul_mbps",
                "f_local_ghz",
                "f_vehicle_ghz",
                "vehicle_capacities",
            }
        )
        self.left = SimSession(
            f"{compare_id}-L",
            SessionCreateRequest(
                **shared, policy=req.left_policy, model_seed=req.left_model_seed
            ),
        )
        self.right = SimSession(
            f"{compare_id}-R",
            SessionCreateRequest(
                **shared, policy=req.right_policy, model_seed=req.right_model_seed
            ),
        )
        self.agree_count = 0
        self.left_wins = 0
        self.right_wins = 0
        self.ties = 0
        self.divergences: list[dict[str, Any]] = []

    def step_many(self, count: int = 1, run_all: bool = False) -> None:
        max_steps = self.left.env.total_slot_tasks if run_all else count
        for _ in range(max_steps):
            if self.left.done and self.right.done:
                break
            el = self.left.step_once()
            er = self.right.step_once()
            if el is None or er is None:
                break
            if el["action"] == er["action"]:
                self.agree_count += 1
            else:
                self.divergences.append(
                    {
                        "step": el["step"],
                        "time_s": el["time_s"],
                        "deadline_ms": round(el["deadline_s"] * 1000.0, 0),
                        "left_label": el["label"],
                        "left_delay_ms": el["total_delay_ms"],
                        "left_tol_ms": el["tolerance_ms"],
                        "right_label": er["label"],
                        "right_delay_ms": er["total_delay_ms"],
                        "right_tol_ms": er["tolerance_ms"],
                    }
                )
                if len(self.divergences) > 80:
                    self.divergences.pop(0)
            if el["tolerance_ms"] + 1e-6 < er["tolerance_ms"]:
                self.left_wins += 1
            elif er["tolerance_ms"] + 1e-6 < el["tolerance_ms"]:
                self.right_wins += 1
            else:
                self.ties += 1

    def snapshot(self) -> dict[str, Any]:
        ls = self.left.snapshot()
        rs = self.right.snapshot()
        steps = min(ls["step_index"], rs["step_index"])
        lk = ls["kpis"]
        rk = rs["kpis"]
        return {
            "compare_id": self.compare_id,
            "left": ls,
            "right": rs,
            "diff": {
                "steps": steps,
                "agree_count": self.agree_count,
                "agree_rate": round(self.agree_count / steps, 4) if steps > 0 else 0.0,
                "delta_mean_tol_ms": round(lk["mean_tolerance_ms"] - rk["mean_tolerance_ms"], 2),
                "delta_p95_tol_ms": round(lk["p95_tolerance_ms"] - rk["p95_tolerance_ms"], 2),
                "delta_drop_rate": round(lk["drop_rate"] - rk["drop_rate"], 4),
                "left_wins": self.left_wins,
                "right_wins": self.right_wins,
                "ties": self.ties,
                "recent_divergences": list(reversed(self.divergences[-40:])),
            },
        }


app = FastAPI(title="VECC 3-Tier Offloading Simulator API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, SimSession] = {}
COMPARES: dict[str, CompareSession] = {}
SESSIONS_LOCK = threading.Lock()
MAX_SESSIONS = 32


def _get_session(session_id: str) -> SimSession:
    with SESSIONS_LOCK:
        sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return sess


def _get_compare(compare_id: str) -> CompareSession:
    with SESSIONS_LOCK:
        comp = COMPARES.get(compare_id)
    if comp is None:
        raise HTTPException(status_code=404, detail=f"Compare session '{compare_id}' not found")
    return comp


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    base_cfg = SimulationConfig.from_yaml(DEFAULT_CONFIG_PATH)
    return {
        "policies": [
            {"id": "manual", "label": "Thủ công (Click node/bảng)"},
            {"id": "aodai", "label": "AODAI (Dueling + Double + EMA)"},
            {"id": "d3qn", "label": "D3QN (Dueling + Double)"},
            {"id": "dqn", "label": "DQN (Value-based)"},
            {"id": "sl", "label": "SL — Trễ nhỏ nhất"},
            {"id": "st", "label": "ST — Tolerance nhỏ nhất"},
            {"id": "random", "label": "Random"},
        ],
        "defaults": {
            "slot": 120,
            "policy": "aodai",
            "seed": 42,
            "include_bs": base_cfg.include_bs,
            "num_vehicles": base_cfg.num_vehicles,
            "include_cloud": base_cfg.include_cloud,
            "backhaul_mbps": base_cfg.backhaul_mbps,
            "f_local_ghz": base_cfg.f_local_ghz,
            "f_vehicle_ghz": base_cfg.f_vehicle_ghz,
        },
        "slot_range": {"min": 0, "max": 199, "test_start": 120, "test_end": 149},
        "checkpoints": _discover_checkpoints(),
    }


@app.post("/api/session")
def create_session(req: SessionCreateRequest) -> dict[str, Any]:
    sid = uuid.uuid4().hex[:12]
    sess = SimSession(sid, req)
    with SESSIONS_LOCK:
        if len(SESSIONS) >= MAX_SESSIONS:
            oldest = next(iter(SESSIONS))
            SESSIONS.pop(oldest, None)
        SESSIONS[sid] = sess
    return sess.snapshot()


@app.get("/api/session/{session_id}")
def read_session(session_id: str) -> dict[str, Any]:
    sess = _get_session(session_id)
    with sess.lock:
        return sess.snapshot()


@app.patch("/api/session/{session_id}/policy")
def update_policy(session_id: str, req: PolicyUpdateRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    with sess.lock:
        sess.set_policy(req.policy, req.model_seed)
        return sess.snapshot()


@app.post("/api/session/{session_id}/step")
def step_session(session_id: str, req: StepRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    with sess.lock:
        if req.action is not None:
            sess.step_once(explicit_action=req.action)
        else:
            max_steps = sess.env.total_slot_tasks if req.run_all else req.count
            for _ in range(max_steps):
                if sess.done:
                    break
                sess.step_once(explicit_action=None)
        return sess.snapshot()


@app.post("/api/compare")
def create_compare(req: CompareCreateRequest) -> dict[str, Any]:
    cid = uuid.uuid4().hex[:12]
    comp = CompareSession(cid, req)
    with SESSIONS_LOCK:
        if len(COMPARES) >= MAX_SESSIONS:
            oldest = next(iter(COMPARES))
            COMPARES.pop(oldest, None)
        COMPARES[cid] = comp
    return comp.snapshot()


@app.get("/api/compare/{compare_id}")
def read_compare(compare_id: str) -> dict[str, Any]:
    comp = _get_compare(compare_id)
    with comp.lock:
        return comp.snapshot()


@app.post("/api/compare/{compare_id}/step")
def step_compare(compare_id: str, req: CompareStepRequest) -> dict[str, Any]:
    comp = _get_compare(compare_id)
    with comp.lock:
        comp.step_many(count=req.count, run_all=req.run_all)
        return comp.snapshot()


# Serve built React frontend when available
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/{full_path:path}")
def serve_frontend(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    index_file = FRONTEND_DIST / "index.html"
    if not index_file.exists():
        raise HTTPException(
            status_code=503,
            detail="Frontend chưa được build. Chạy: cd web/frontend && npm run build",
        )
    target = (FRONTEND_DIST / full_path).resolve()
    if full_path and target.is_file() and str(target).startswith(str(FRONTEND_DIST.resolve())):
        return FileResponse(target)
    return FileResponse(index_file)
