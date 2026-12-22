"""Cross-check demo/engine.js against the Python VecEnv.

Runs slot 120 with SL, ST, and any exported RL models (dqn, d3qn, aodai),
writes reference traces to a temp JSON, then asks Node to replay the same
slot/policies and compare every step (action + delay breakdown).

Usage:
    python scripts/verify_demo_engine.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents import AODAIAgent, DQNAgent, ShortestLatencyAgent, ShortestToleranceAgent  # noqa: E402
from src.vec.config import SimulationConfig  # noqa: E402
from src.vec.env import VecEnv  # noqa: E402

SLOT = 120


def trace_policy(policy_name: str, ckpt_path: Path | None = None) -> list[dict]:
    cfg = SimulationConfig.from_yaml(ROOT / "configs" / "paper_5vs.yaml")
    env = VecEnv(config=cfg, root_dir=ROOT, seed=cfg.seed)
    state = env.reset(slot_idx=SLOT, carry_queues=False)

    if policy_name == "sl":
        agent = ShortestLatencyAgent(env, cfg.state_dim, cfg.action_dim, seed=cfg.seed)
    elif policy_name == "st":
        agent = ShortestToleranceAgent(env, cfg.state_dim, cfg.action_dim, seed=cfg.seed)
    elif policy_name == "aodai":
        agent = AODAIAgent(cfg.state_dim, cfg.action_dim, seed=cfg.seed)
        agent.load(ckpt_path)
    else:
        agent = DQNAgent(
            cfg.state_dim,
            cfg.action_dim,
            seed=cfg.seed,
            double=(policy_name == "d3qn"),
            dueling=(policy_name == "d3qn"),
        )
        agent.load(ckpt_path)
    agent.set_eval(True)

    steps = []
    done = False
    while not done:
        action = agent.select_action(state)
        state, _reward, done, info = env.step(action)
        steps.append(
            {
                "action": int(action),
                "delay": float(info["delay"]),
                "tx_in": float(info["tx_in"]),
                "wait": float(info["wait_queue"]),
                "exec": float(info["exec_time"]),
                "tx_out": float(info["tx_out"]),
            }
        )
    return steps


def main() -> None:
    traces = {"sl": trace_policy("sl"), "st": trace_policy("st")}
    for algo in ("dqn", "d3qn", "aodai"):
        candidates = [
            ROOT / "results" / f"{algo}_multi" / "seed42" / "q_net.pt",
            ROOT / "results" / f"{algo}_seed42" / "q_net.pt",
        ]
        ckpt = next((p for p in candidates if p.exists()), None)
        if ckpt is not None:
            traces[algo] = trace_policy(algo, ckpt_path=ckpt)

    expected = {"slot": SLOT, "traces": traces}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(expected, fh)
        tmp_path = fh.name

    result = subprocess.run(
        ["node", str(ROOT / "scripts" / "verify_demo_engine.js"), tmp_path],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        sys.exit(result.returncode)
    Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
