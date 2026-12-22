from fastapi.testclient import TestClient

from web.backend.server import app


client = TestClient(app)


def test_meta_lists_five_algorithms_and_checkpoints():
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    data = resp.json()
    policy_ids = [p["id"] for p in data["policies"]]
    assert set(policy_ids) == {"manual", "random", "sl", "st", "dqn", "aodai"}
    assert "dqn" in data["checkpoints"]
    assert "aodai" in data["checkpoints"]


def test_aodai_session_step_and_policy_switch():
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
    assert snap["cloud"]["enabled"] is True
    assert len(snap["candidates"]) == 7
    assert snap["model_info"]["loaded"] is True
    assert snap["candidates"][0]["q_value"] is not None

    # Execute 5 steps with AODAI
    step_resp = client.post(f"/api/session/{sid}/step", json={"count": 5})
    assert step_resp.status_code == 200
    snap2 = step_resp.json()
    assert snap2["step_index"] == 5
    assert snap2["kpis"]["processed"] == 5
    assert len(snap2["recent_log"]) == 5

    # Switch to SL mid-slot without resetting progress
    patch_resp = client.patch(f"/api/session/{sid}/policy", json={"policy": "sl"})
    assert patch_resp.status_code == 200
    snap3 = patch_resp.json()
    assert snap3["step_index"] == 5
    assert snap3["config"]["policy"] == "sl"
    assert snap3["candidates"][0]["q_value"] is None


def test_scenario_override_no_cloud_and_three_vehicles():
    resp = client.post(
        "/api/session",
        json={
            "slot": 121,
            "policy": "aodai",
            "seed": 42,
            "num_vehicles": 3,
            "backhaul_mbps": 5.0,
            "include_cloud": False,
        },
    )
    assert resp.status_code == 200
    snap = resp.json()
    assert snap["config"]["action_dim"] == 4
    assert len(snap["vehicles"]) == 3
    assert snap["cloud"]["enabled"] is False
    assert snap["model_info"]["loaded"] is False
    assert snap["model_info"]["warning"] is not None

    # Explicit manual action to BS (0)
    step_resp = client.post(f"/api/session/{snap['session_id']}/step", json={"action": 0})
    assert step_resp.status_code == 200
    assert step_resp.json()["last_step"]["action"] == 0


def test_serves_built_frontend_index():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "VECC 3-Tier Offloading Simulator" in resp.text
