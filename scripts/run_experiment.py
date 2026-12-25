import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agents import AODAIAgent, DQNAgent, RandomAgent, ShortestLatencyAgent, ShortestToleranceAgent
from src.vec import SimulationConfig, VecEnv, summarize_records

DQN_ALGOS = {"dqn", "d3qn", "aodai"}


def build_agent(algo: str, env: VecEnv, cfg: SimulationConfig, seed: int):
    name = algo.lower()
    if name == "random":
        return RandomAgent(cfg.state_dim, cfg.action_dim, seed=seed)
    if name == "sl":
        return ShortestLatencyAgent(env, cfg.state_dim, cfg.action_dim, seed=seed)
    if name == "st":
        return ShortestToleranceAgent(env, cfg.state_dim, cfg.action_dim, seed=seed)
    if name == "aodai":
        return AODAIAgent(
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            lr=cfg.lr,
            gamma=cfg.gamma,
            batch_size=cfg.batch_size,
            buffer_capacity=cfg.buffer_capacity,
            warmup_steps=cfg.warmup_steps,
            train_interval=cfg.train_interval_aodai,
            target_update_tau=cfg.target_update_tau,
            hard_update_every=cfg.hard_update_every,
            eps_start=cfg.eps_start,
            eps_decay=cfg.eps_decay,
            eps_decay_interval=cfg.tasks_per_slot * cfg.eps_decay_slots,
            eps_min=cfg.eps_min,
            seed=seed,
            expectation_krate=cfg.expectation_update_krate,
        )
    if name in DQN_ALGOS:
        return DQNAgent(
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            lr=cfg.lr,
            gamma=cfg.gamma,
            batch_size=cfg.batch_size,
            buffer_capacity=cfg.buffer_capacity,
            warmup_steps=cfg.warmup_steps,
            train_interval=cfg.train_interval_dqn,
            target_update_tau=cfg.target_update_tau,
            hard_update_every=cfg.hard_update_every,
            eps_start=cfg.eps_start,
            eps_decay=cfg.eps_decay,
            eps_decay_interval=cfg.tasks_per_slot * cfg.eps_decay_slots,
            eps_min=cfg.eps_min,
            seed=seed,
            double=(name == "d3qn"),
            dueling=(name == "d3qn"),
        )
    raise ValueError(
        f"Unsupported algo '{algo}'. Available: random, sl, st, dqn, d3qn, aodai"
    )


def run_slot(
    env: VecEnv,
    agent,
    train: bool,
    carry_queues: bool | None = None,
) -> tuple[dict, list[dict]]:
    obs = env.reset(carry_queues=carry_queues)
    done = False
    losses = []
    info = {}
    while not done:
        action = agent.select_action(obs)
        next_obs, reward, done, info = env.step(action)
        if train and not done:
            loss = agent.observe(obs, action, reward, next_obs, done)
            if loss is not None:
                losses.append(loss)
        obs = next_obs

    m = info["slot_metrics"]
    row = {
        "phase": "train" if train else "test",
        "slot": m.slot,
        "num_tasks": m.num_tasks,
        "mean_tolerance_ms": m.mean_tolerance_ms,
        "p95_tolerance_ms": m.p95_tolerance_ms,
        "max_tolerance_ms": m.max_tolerance_ms,
        "mean_delay_ms": m.mean_delay_ms,
        "drop_rate": m.drop_rate,
        "mean_reward": m.mean_reward,
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "offload_shares": json.dumps([round(x, 4) for x in m.offload_shares]),
    }
    return row, list(env.records)


def run_seed(
    algo: str,
    cfg: SimulationConfig,
    seed: int,
    root: Path,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict], list[dict], dict]:
    env = VecEnv(cfg, root_dir=root, seed=seed)
    agent = build_agent(algo, env, cfg, seed)
    is_trainable = algo.lower() in DQN_ALGOS

    rows: list[dict] = []
    t0 = time.perf_counter()
    if is_trainable:
        agent.set_eval(False)
        for _ in range(cfg.train_slots):
            row, _ = run_slot(env, agent, train=True)
            rows.append(row)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            agent.save(checkpoint_path)
    t_train = time.perf_counter() - t0

    agent.set_eval(True)
    env.set_slot_index(cfg.train_slots)
    t1 = time.perf_counter()
    test_records: list[dict] = []
    for test_idx in range(cfg.test_slots):
        row, records = run_slot(
            env,
            agent,
            train=False,
            carry_queues=(False if test_idx == 0 else None),
        )
        rows.append(row)
        test_records.extend(records)
    t_test = time.perf_counter() - t1

    agg = summarize_records(test_records, cfg.action_dim)
    cfg_dict = asdict(cfg)
    cfg_hash = hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode()).hexdigest()[:12]
    summary = {
        "algo": algo,
        "seed": seed,
        "config_hash": cfg_hash,
        "train_slots": cfg.train_slots if is_trainable else 0,
        "test_slots": cfg.test_slots,
        "test_num_tasks": agg["num_tasks"],
        "test_mean_tolerance_ms": agg["mean_tolerance_ms"],
        "test_p95_tolerance_ms": agg["p95_tolerance_ms"],
        "test_max_tolerance_ms": agg["max_tolerance_ms"],
        "test_mean_delay_ms": agg["mean_delay_ms"],
        "test_drop_rate": agg["drop_rate"],
        "test_mean_reward": agg["mean_reward"],
        "offload_shares": [round(x, 4) for x in agg["offload_shares"]],
        "train_time_s": round(t_train, 3),
        "test_time_s": round(t_test, 3),
    }
    return rows, test_records, summary


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_summaries(summaries: list[dict]) -> dict:
    keys = [
        "test_mean_tolerance_ms",
        "test_p95_tolerance_ms",
        "test_max_tolerance_ms",
        "test_mean_delay_ms",
        "test_drop_rate",
        "test_mean_reward",
    ]
    out = {
        "algo": summaries[0]["algo"],
        "config_hash": summaries[0]["config_hash"],
        "seeds": [s["seed"] for s in summaries],
        "train_slots": summaries[0]["train_slots"],
        "test_slots": summaries[0]["test_slots"],
        "per_seed": summaries,
    }
    for key in keys:
        values = np.array([s[key] for s in summaries], dtype=np.float64)
        out[key] = float(values.mean())
        out[f"{key}_std"] = float(values.std(ddof=0))
    shares = np.array([s["offload_shares"] for s in summaries], dtype=np.float64)
    out["offload_shares"] = [round(float(x), 4) for x in shares.mean(axis=0)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VEC offloading experiment.")
    parser.add_argument(
        "--algo",
        required=True,
        choices=["random", "sl", "st", "dqn", "d3qn", "aodai"],
    )
    parser.add_argument("--config", default="configs/paper_5vs.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--num-vehicles", type=int, default=None)
    parser.add_argument("--no-cloud", action="store_true")
    parser.add_argument("--no-bs", action="store_true")
    parser.add_argument("--backhaul-mbps", type=float, default=None)
    parser.add_argument("--interference-dbm", type=float, default=None)
    parser.add_argument("--vehicle-capacities", type=float, nargs="+", default=None)
    parser.add_argument("--gps-horizon-s", type=float, default=None)
    parser.add_argument("--train-slots", type=int, default=None)
    parser.add_argument("--test-slots", type=int, default=None)
    args = parser.parse_args()

    cfg = SimulationConfig.from_yaml(ROOT / args.config)
    overrides = asdict(cfg)
    if args.num_vehicles is not None:
        overrides["num_vehicles"] = args.num_vehicles
        overrides["vehicle_capacities"] = []
    if args.no_cloud:
        overrides["include_cloud"] = False
    if args.no_bs:
        overrides["include_bs"] = False
    if args.backhaul_mbps is not None:
        overrides["backhaul_mbps"] = args.backhaul_mbps
    if args.interference_dbm is not None:
        overrides["interference_dbm"] = args.interference_dbm
    if args.vehicle_capacities is not None:
        overrides["vehicle_capacities"] = list(args.vehicle_capacities)
    if args.gps_horizon_s is not None:
        overrides["gps_horizon_s"] = args.gps_horizon_s
    if args.train_slots is not None:
        overrides["train_slots"] = args.train_slots
    if args.test_slots is not None:
        overrides["test_slots"] = args.test_slots
    cfg = SimulationConfig(**overrides)
    seeds = args.seeds if args.seeds else [cfg.seed if args.seed is None else args.seed]
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif len(seeds) == 1:
        out_dir = ROOT / f"results/{args.algo}_seed{seeds[0]}"
    else:
        out_dir = ROOT / f"results/{args.algo}_multi"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    summaries: list[dict] = []
    for seed in seeds:
        seed_dir = out_dir / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = (seed_dir / "q_net.pt") if args.algo.lower() in DQN_ALGOS else None
        rows, _, summary = run_seed(
            args.algo,
            cfg,
            seed,
            ROOT,
            checkpoint_path=ckpt_path,
        )
        write_rows(seed_dir / "slot_metrics.csv", rows)
        with open(seed_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        for row in rows:
            all_rows.append({"seed": seed, **row})
        summaries.append(summary)

    write_rows(out_dir / "slot_metrics.csv", all_rows)
    agg = aggregate_summaries(summaries)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
