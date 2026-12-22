"""Export real simulator inputs to demo/data.js for the step-by-step web UI.

Usage:
    python scripts/export_demo_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vec.config import SimulationConfig  # noqa: E402
from src.vec.data_loader import load_task_slot  # noqa: E402
from src.vec.mobility import BusMobility  # noqa: E402

SLOTS = [120, 121, 122]
OUT = ROOT / "demo" / "data.js"
MODELS_OUT = ROOT / "demo" / "models.js"
RL_EXPORT_CANDIDATES = [
    ("dqn", False),
    ("d3qn", True),
    ("aodai", True),
]


def round_trace(trace):
    return [[round(float(d), 9), round(float(t), 6)] for d, t in trace]


def _round_nested(val):
    if isinstance(val, list):
        return [_round_nested(x) for x in val]
    return round(float(val), 8)


def export_models() -> dict:
    try:
        import torch
    except ImportError:
        return {}

    models = {}
    for algo, dueling in RL_EXPORT_CANDIDATES:
        candidates = [
            ROOT / "results" / f"{algo}_multi" / "seed42" / "q_net.pt",
            ROOT / "results" / f"{algo}_seed42" / "q_net.pt",
        ]
        ckpt = next((p for p in candidates if p.exists()), None)
        if ckpt is None:
            continue
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if dueling:
            models[algo] = {
                "algo": algo,
                "dueling": True,
                "f0_w": _round_nested(sd["feature.0.weight"].tolist()),
                "f0_b": _round_nested(sd["feature.0.bias"].tolist()),
                "f2_w": _round_nested(sd["feature.2.weight"].tolist()),
                "f2_b": _round_nested(sd["feature.2.bias"].tolist()),
                "val_w": _round_nested(sd["value.weight"].tolist()),
                "val_b": _round_nested(sd["value.bias"].tolist()),
                "adv_w": _round_nested(sd["advantage.weight"].tolist()),
                "adv_b": _round_nested(sd["advantage.bias"].tolist()),
            }
        else:
            models[algo] = {
                "algo": algo,
                "dueling": False,
                "l0_w": _round_nested(sd["net.0.weight"].tolist()),
                "l0_b": _round_nested(sd["net.0.bias"].tolist()),
                "l2_w": _round_nested(sd["net.2.weight"].tolist()),
                "l2_b": _round_nested(sd["net.2.bias"].tolist()),
                "l4_w": _round_nested(sd["net.4.weight"].tolist()),
                "l4_b": _round_nested(sd["net.4.bias"].tolist()),
            }
    return models


def main() -> None:
    cfg = SimulationConfig.from_yaml(ROOT / "configs" / "paper_5vs.yaml")
    mobility = BusMobility.from_directory(
        gps_dir=ROOT / cfg.gps_dir,
        num_vehicles=cfg.num_vehicles,
        max_points=cfg.gps_max_points,
        fallback_distance=cfg.fallback_distance,
        horizon_s=cfg.gps_horizon_s,
    )

    slots = {}
    for slot in SLOTS:
        path = ROOT / cfg.task_dir / f"datatask{slot}.csv"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        tasks = load_task_slot(path)
        slots[str(slot)] = [
            [round(float(v), 9) for v in row] for row in tasks.tolist()
        ]

    payload = {
        "config": {
            "num_vehicles": cfg.num_vehicles,
            "tasks_per_slot": cfg.tasks_per_slot,
            "f_local_ghz": cfg.f_local_ghz,
            "f_vehicle_ghz": cfg.f_vehicle_ghz,
            "f_cloud_ghz": cfg.f_cloud_ghz,
            "backhaul_mbps": cfg.backhaul_mbps,
            "bandwidth_mhz": cfg.bandwidth_mhz,
            "tx_power_dbm": cfg.tx_power_dbm,
            "noise_dbm": cfg.noise_dbm,
            "interference_dbm": cfg.interference_dbm,
            "path_loss_alpha": cfg.path_loss_alpha,
            "fallback_distance": cfg.fallback_distance,
            "carry_queues_across_slots": cfg.carry_queues_across_slots,
            "normalize_state": cfg.normalize_state,
            "dist_norm": cfg.dist_norm,
            "queue_norm": cfg.queue_norm,
            "cpu_norm": cfg.cpu_norm,
            "size_norm": cfg.size_norm,
            "deadline_norm": cfg.deadline_norm,
        },
        "traces": [round_trace(tr.tolist()) for tr in mobility.traces],
        "slots": slots,
        "source": "data/tasks/data800 + data/gps (xe1..xe5), configs/paper_5vs.yaml",
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    OUT.write_text(
        "(function(root){var SIM_DATA=" + body + ";"
        "if(typeof module!=='undefined'&&module.exports){module.exports=SIM_DATA;}"
        "else{root.SIM_DATA=SIM_DATA;}})(globalThis);\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")
    print(f"slots: {list(slots)} | vehicles: {cfg.num_vehicles} | tasks/slot: {len(next(iter(slots.values())))}")

    models = export_models()
    m_body = json.dumps(models, ensure_ascii=False, separators=(",", ":"))
    MODELS_OUT.write_text(
        "(function(root){var RL_MODELS=" + m_body + ";"
        "if(typeof module!=='undefined'&&module.exports){module.exports=RL_MODELS;}"
        "else{root.RL_MODELS=RL_MODELS;}})(globalThis);\n",
        encoding="utf-8",
    )
    print(f"wrote {MODELS_OUT} ({MODELS_OUT.stat().st_size / 1024:.1f} KB, models={list(models)})")


if __name__ == "__main__":
    main()
