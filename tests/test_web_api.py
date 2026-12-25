import pytest
from fastapi.testclient import TestClient

from src.agents import AODAIAgent
from src.vec import SimulationConfig
from web.backend import server


client = TestClient(server.app)


@pytest.fixture
def aodai_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    cfg = SimulationConfig.from_yaml(server.DEFAULT_CONFIG_PATH)
    checkpoint = tmp_path / "results" / "aodai_multi" / "seed42" / "q_net.pt"
    checkpoint.parent.mkdir(parents=True)
    AODAIAgent(cfg.state_dim, cfg.action_dim, seed=42, device="cpu").save(checkpoint)


def test_meta_lists_algorithms_and_checkpoints():
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    data = resp.json()
    policy_ids = [p["id"] for p in data["policies"]]
    assert set(policy_ids) == {
        "manual",
        "random",
        "sl",
        "st",
        "dqn",
        "d3qn",
        "aodai",
    }
    assert set(data["checkpoints"].keys()) == {"dqn", "d3qn", "aodai"}
    assert data["defaults"]["include_bs"] is True


def test_aodai_session_step_series_and_policy_switch(aodai_checkpoint):
    resp = client.post(
        "/api/session",
        json={
            "slot": 120,
            "policy": "aodai",
            "seed": 42,
            "num_vehicles": 5,
            "backhaul_mbps": 9.2,
            "include_cloud": True,
        },
    )
    assert resp.status_code == 200
    snap = resp.json()
    sid = snap["session_id"]
    assert snap["config"]["action_dim"] == 7
    assert len(snap["vehicles"]) == 5
    assert snap["bs"]["enabled"] is True
    assert snap["cloud"]["enabled"] is True
    assert len(snap["candidates"]) == 7
    assert snap["model_info"]["loaded"] is True
    assert snap["candidates"][0]["q_value"] is not None
    assert snap["mobility_bounds"]["has_xy"] is True
    assert snap["vehicles"][0]["x"] is not None

    # Execute 5 steps with AODAI
    step_resp = client.post(f"/api/session/{sid}/step", json={"count": 5})
    assert step_resp.status_code == 200
    snap2 = step_resp.json()
    assert snap2["step_index"] == 5
    assert snap2["kpis"]["processed"] == 5
    assert len(snap2["recent_log"]) == 5
    assert len(snap2["series"]) == 5

    # Switch to SL mid-slot without resetting progress
    patch_resp = client.patch(f"/api/session/{sid}/policy", json={"policy": "sl"})
    assert patch_resp.status_code == 200
    snap3 = patch_resp.json()
    assert snap3["step_index"] == 5
    assert snap3["config"]["policy"] == "sl"
    assert snap3["candidates"][0]["q_value"] is None


def test_scenario_override_ablation_and_validation(aodai_checkpoint):
    # All tiers disabled -> HTTP 400
    bad = client.post(
        "/api/session",
        json={
            "slot": 120,
            "policy": "sl",
            "include_bs": False,
            "num_vehicles": 0,
            "include_cloud": False,
        },
    )
    assert bad.status_code == 400

    # No Cloud + 3 heterogeneous vehicles
    resp = client.post(
        "/api/session",
        json={
            "slot": 121,
            "policy": "aodai",
            "seed": 42,
            "include_bs": True,
            "num_vehicles": 3,
            "vehicle_capacities": [1.5, 2.0, 3.0],
            "backhaul_mbps": 5.0,
            "include_cloud": False,
        },
    )
    assert resp.status_code == 200
    snap = resp.json()
    assert snap["config"]["action_dim"] == 4
    assert len(snap["vehicles"]) == 3
    assert [v["cpu_ghz"] for v in snap["vehicles"]] == [1.5, 2.0, 3.0]
    assert snap["cloud"]["enabled"] is False
    assert snap["model_info"]["loaded"] is False
    assert snap["model_info"]["warning"] is not None

    # Explicit manual action to BS (0)
    step_resp = client.post(f"/api/session/{snap['session_id']}/step", json={"action": 0})
    assert step_resp.status_code == 200
    assert step_resp.json()["last_step"]["action"] == 0


def test_side_by_side_compare_api(aodai_checkpoint):
    resp = client.post(
        "/api/compare",
        json={
            "slot": 120,
            "seed": 42,
            "left_policy": "aodai",
            "right_policy": "sl",
            "num_vehicles": 5,
            "backhaul_mbps": 9.2,
            "include_cloud": True,
        },
    )
    assert resp.status_code == 200
    comp = resp.json()
    cid = comp["compare_id"]
    assert comp["left"]["config"]["policy"] == "aodai"
    assert comp["right"]["config"]["policy"] == "sl"
    assert comp["diff"]["steps"] == 0

    step_resp = client.post(f"/api/compare/{cid}/step", json={"count": 20})
    assert step_resp.status_code == 200
    comp2 = step_resp.json()
    assert comp2["left"]["step_index"] == 20
    assert comp2["right"]["step_index"] == 20
    assert comp2["diff"]["steps"] == 20
    assert (
        comp2["diff"]["left_wins"] + comp2["diff"]["right_wins"] + comp2["diff"]["ties"] == 20
    )


def test_serves_built_frontend_index():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "VECC 3-Tier Offloading Simulator" in resp.text
