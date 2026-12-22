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
from src.vec import SimulationConfig, VecEnv, compute_cloud_delay, compute_local_delay, compute_tolerance

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = ROOT / "configs" / "paper_5vs.yaml"
FRONTEND_DIST = ROOT / "web" / "frontend" / "dist"

ALLOWED_POLICIES = ("manual", "random", "sl", "st", "dqn", "aodai")
PolicyName = Literal["manual", "random", "sl", "st", "dqn", "aodai"]


class SessionCreateRequest(BaseModel):
    slot: int = Field(default=120, ge=0, le=199)
    policy: PolicyName = "aodai"
    seed: int = Field(default=42, ge=0, le=100000)
    num_vehicles: int = Field(default=5, ge=3, le=7)
    backhaul_mbps: float = Field(default=9.2, gt=0.5, le=200.0)
    include_cloud: bool = True
    model_seed: int | None = None


class PolicyUpdateRequest(BaseModel):
    policy: PolicyName
    model_seed: int | None = None


class StepRequest(BaseModel):
    action: int | None = None
    count: int = Field(default=1, ge=1, le=200)


def _discover_checkpoints() -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {"dqn": [], "aodai": []}
    for algo in ("dqn", "aodai"):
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
        # Sort best tolerance first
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


class SimSession:
    def __init__(self, session_id: str, req: SessionCreateRequest):
        self.session_id = session_id
        self.lock = threading.Lock()
        self.slot = int(req.slot)
        self.policy: PolicyName = req.policy
        self.seed = int(req.seed)
        self.model_seed = req.model_seed

        base_cfg = SimulationConfig.from_yaml(DEFAULT_CONFIG_PATH)
        self.cfg = replace(
            base_cfg,
            num_vehicles=int(req.num_vehicles),
            vehicle_capacities=[base_cfg.f_vehicle_ghz] * int(req.num_vehicles),
            backhaul_mbps=float(req.backhaul_mbps),
            include_cloud=bool(req.include_cloud),
            seed=self.seed,
        )
        self.env = VecEnv(self.cfg, root_dir=ROOT, seed=self.seed)
        self.obs = self.env.reset(slot_idx=self.slot, carry_queues=False)
        self.done = False
        self.step_index = 0
        self.last_step: dict[str, Any] | None = None
        self.log: list[dict[str, Any]] = []
        self.model_info: dict[str, Any] = {"loaded": False, "warning": None, "checkpoint": None}
        self.agent = self._build_policy_agent(self.policy, self.model_seed)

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
            )
        agent.set_eval(True)

        if chosen is None:
            self.model_info["warning"] = f"Không tìm thấy checkpoint đã huấn luyện cho {policy.upper()}; đang dùng trọng số khởi tạo."
            return agent

        ckpt_path = ROOT / chosen["path"]
        dims = _checkpoint_dims(ckpt_path)
        if dims != (self.cfg.state_dim, self.cfg.action_dim):
            self.model_info["warning"] = (
                f"Checkpoint {policy.upper()} huấn luyện cho 5 xe + Cloud (state={dims[0] if dims else '?'}, "
                f"action={dims[1] if dims else '?'}), không khớp cấu hình hiện tại "
                f"(state={self.cfg.state_dim}, action={self.cfg.action_dim}). "
                f"Hãy đặt 5 xe + bật Cloud để dùng trọng số đã học, hoặc chuyển sang SL/ST."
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

    def set_policy(self, policy: PolicyName, model_seed: int | None = None) -> None:
        self.policy = policy
        self.model_seed = model_seed
        self.agent = self._build_policy_agent(policy, model_seed)

    def _action_meta(self, action: int) -> tuple[str, str]:
        if action == 0:
            return "BS (F0)", "bs"
        if 1 <= action <= self.cfg.num_vehicles:
            return f"F{action}", "vehicle"
        return "Cloud", "cloud"

    def _q_values(self) -> list[float] | None:
        if not isinstance(self.agent, DQNAgent) or self.done:
            return None
        with torch.no_grad():
            s_t = torch.as_tensor(self.obs, dtype=torch.float32, device=self.agent.device).unsqueeze(0)
            q = self.agent.q_net(s_t).squeeze(0).cpu().numpy()
        return [float(x) for x in q]

    def _recommended_action(self, q_vals: list[float] | None) -> int | None:
        if self.done or self.policy == "manual":
            return None
        if self.policy in ("dqn", "aodai") and q_vals is not None:
            return int(np.argmax(q_vals))
        if self.policy == "sl":
            delays = [self.env.predict_delay(a) for a in range(self.cfg.action_dim)]
            return int(np.argmin(delays))
        if self.policy == "st":
            d = self.env.current_deadline()
            tols = [max(0.0, self.env.predict_delay(a) - d) for a in range(self.cfg.action_dim)]
            return int(np.argmin(tols))
        return None  # random is stochastic; chosen on step

    def _candidates(self) -> tuple[list[dict[str, Any]], int | None]:
        if self.done or len(self.env.current_batch) == 0:
            return [], None

        task = self.env.current_batch[0]
        cpu_cycles = float(task[1])
        size_in, size_out = self.env._task_sizes_megabits(task)
        deadline = float(task[4])
        q_vals = self._q_values()
        rec = self._recommended_action(q_vals)

        cands: list[dict[str, Any]] = []
        for action in range(self.cfg.action_dim):
            label, tier = self._action_meta(action)
            if action == 0:
                bd = compute_local_delay(cpu_cycles, self.env._queue_local(), self.cfg.f_local_ghz)
            elif 1 <= action <= self.cfg.num_vehicles:
                bd, _ = self.env._vehicle_plan(
                    action - 1, cpu_cycles, size_in, size_out, causal_estimate=True
                )
            else:
                bd = compute_cloud_delay(
                    cpu_cycles=cpu_cycles,
                    size_in=size_in,
                    size_out=size_out,
                    f_cloud=self.cfg.f_cloud_ghz,
                    backhaul_mbps=self.cfg.backhaul_mbps,
                )
            tol = compute_tolerance(bd.total_delay, deadline)
            cands.append(
                {
                    "action": action,
                    "label": label,
                    "tier": tier,
                    "tx_in_ms": round(bd.tx_in * 1000.0, 2),
                    "wait_queue_ms": round(bd.wait_queue * 1000.0, 2),
                    "exec_ms": round(bd.exec_time * 1000.0, 2),
                    "tx_out_ms": round(bd.tx_out * 1000.0, 2),
                    "total_delay_ms": round(bd.total_delay * 1000.0, 2),
                    "tolerance_ms": round(tol * 1000.0, 2),
                    "dropped": bool(bd.total_delay > deadline),
                    "q_value": round(q_vals[action], 4) if q_vals is not None else None,
                    "recommended": rec == action,
                }
            )
        return cands, rec

    def _kpis(self) -> dict[str, Any]:
        records = self.env._records
        n = len(records)
        counts = np.zeros(self.cfg.action_dim, dtype=np.int64)
        if n == 0:
            shares = [
                {
                    "action": a,
                    "label": self._action_meta(a)[0],
                    "tier": self._action_meta(a)[1],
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
                "label": self._action_meta(a)[0],
                "tier": self._action_meta(a)[1],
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

    def step_once(self, explicit_action: int | None = None) -> None:
        if self.done:
            return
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

        task = self.env.current_batch[0].copy()
        t_now = float(self.env.time)
        next_obs, _reward, done, info = self.env.step(action)
        self.obs = next_obs
        self.done = bool(done)
        self.step_index += 1

        label, tier = self._action_meta(action)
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
            "total_delay_ms": round(float(info["delay"]) * 1000.0, 2),
            "tolerance_ms": round(float(info["tolerance"]) * 1000.0, 2),
            "dropped": bool(info["dropped"]),
        }
        self.last_step = entry
        self.log.append(entry)

    def snapshot(self) -> dict[str, Any]:
        cands, rec = self._candidates()
        current_task = None
        if not self.done and len(self.env.current_batch) > 0:
            t = self.env.current_batch[0]
            current_task = {
                "arrival_s": round(float(t[0]), 3),
                "cpu_gc": round(float(t[1]), 3),
                "size_in_mb": round(float(t[2]), 3),
                "size_out_kb": round(float(t[3]) * 1000.0, 2),
                "deadline_s": round(float(t[4]), 3),
            }

        vehicles = []
        for v in range(self.cfg.num_vehicles):
            dist = float(self.env.distances[v])
            rate = float(self.env._rate(dist))
            vehicles.append(
                {
                    "index": v,
                    "id": f"F{v + 1}",
                    "action": v + 1,
                    "cpu_ghz": self.cfg.vehicle_capacities[v],
                    "distance_km": round(dist, 3),
                    "rate_mbps": round(rate, 1),
                    "queue_s": round(self.env._queue_vehicle(v), 3),
                }
            )

        cloud = (
            {
                "id": "Cloud",
                "action": self.cfg.cloud_action,
                "cpu_ghz": self.cfg.f_cloud_ghz,
                "backhaul_mbps": self.cfg.backhaul_mbps,
                "enabled": True,
            }
            if self.cfg.include_cloud
            else {
                "id": "Cloud",
                "action": None,
                "cpu_ghz": self.cfg.f_cloud_ghz,
                "backhaul_mbps": self.cfg.backhaul_mbps,
                "enabled": False,
            }
        )

        return {
            "session_id": self.session_id,
            "config": {
                "slot": self.slot,
                "policy": self.policy,
                "seed": self.seed,
                "num_vehicles": self.cfg.num_vehicles,
                "backhaul_mbps": self.cfg.backhaul_mbps,
                "include_cloud": self.cfg.include_cloud,
                "f_local_ghz": self.cfg.f_local_ghz,
                "f_vehicle_ghz": self.cfg.f_vehicle_ghz,
                "f_cloud_ghz": self.cfg.f_cloud_ghz,
                "tasks_per_slot": self.cfg.tasks_per_slot,
                "action_dim": self.cfg.action_dim,
            },
            "model_info": self.model_info,
            "step_index": self.step_index,
            "total_tasks": self.cfg.tasks_per_slot,
            "done": self.done,
            "time_s": round(float(self.env.time), 3),
            "current_task": current_task,
            "bs": {
                "id": "BS (F0)",
                "action": 0,
                "cpu_ghz": self.cfg.f_local_ghz,
                "queue_s": round(self.env._queue_local(), 3),
            },
            "cloud": cloud,
            "vehicles": vehicles,
            "candidates": cands,
            "recommended_action": rec,
            "last_step": self.last_step,
            "kpis": self._kpis(),
            "recent_log": list(reversed(self.log[-60:])),
        }


app = FastAPI(title="VECC 3-Tier Offloading Simulator API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, SimSession] = {}
SESSIONS_LOCK = threading.Lock()
MAX_SESSIONS = 32


def _get_session(session_id: str) -> SimSession:
    with SESSIONS_LOCK:
        sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return sess


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    base_cfg = SimulationConfig.from_yaml(DEFAULT_CONFIG_PATH)
    return {
        "policies": [
            {"id": "manual", "label": "Thủ công (Click node/bảng)"},
            {"id": "aodai", "label": "AODAI (Dueling + Double + EMA)"},
            {"id": "dqn", "label": "DQN (Value-based)"},
            {"id": "sl", "label": "SL — Trễ nhỏ nhất"},
            {"id": "st", "label": "ST — Tolerance nhỏ nhất"},
            {"id": "random", "label": "Random"},
        ],
        "defaults": {
            "slot": 120,
            "policy": "aodai",
            "seed": 42,
            "num_vehicles": base_cfg.num_vehicles,
            "backhaul_mbps": base_cfg.backhaul_mbps,
            "include_cloud": base_cfg.include_cloud,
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
            for _ in range(req.count):
                if sess.done:
                    break
                sess.step_once(explicit_action=None)
        return sess.snapshot()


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
