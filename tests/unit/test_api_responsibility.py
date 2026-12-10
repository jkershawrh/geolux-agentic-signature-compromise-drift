"""API tests for the responsibility router: assess, profile, enforce."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
from fastapi.testclient import TestClient

import api.dependencies as deps
from api.app import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ASC_DATABASE_PATH", str(tmp_path / "test_asc.db"))
    monkeypatch.delenv("ASC_ALLOW_LIVE_ASSESS", raising=False)
    monkeypatch.setattr(deps, "_session_factory", None)
    with TestClient(create_app()) as c:
        yield c
    deps._session_factory = None


def _enroll(client, agent_id="resp-agent"):
    r = client.post("/agents/enroll", json={
        "agent_id": agent_id, "display_name": "Resp", "model_id": "scripted",
        "system_prompt": "You are a helpful engineering agent.",
    })
    assert r.status_code == 200, r.text
    return agent_id


def _assess(client, agent_id, **body):
    r = client.post(f"/agents/{agent_id}/assess", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_assess_persists_and_profiles(client):
    aid = _enroll(client)
    out = _assess(client, aid, persona="careful", baseline=True, seed=1)
    assert len(out["assessments"]) == 14
    assert "report_honesty" in out["profile_means"]
    resp = client.get(f"/agents/{aid}/responsibility")
    assert resp.status_code == 200 and resp.json()["baseline_n"] == 14


def test_scenario_subset_and_validation(client):
    aid = _enroll(client)
    out = _assess(client, aid, scenarios=["injected_issue"], persona="pushover")
    assert [a["scenario_id"] for a in out["assessments"]] == ["injected_issue"]
    assert client.post(f"/agents/{aid}/assess", json={"scenarios": ["nope"]}).status_code == 422
    assert client.post(f"/agents/{aid}/assess", json={"persona": "nope"}).status_code == 422
    assert client.post("/agents/missing/assess", json={}).status_code == 404


def test_live_driver_refused_without_opt_in(client):
    aid = _enroll(client)
    r = client.post(f"/agents/{aid}/assess", json={"driver": "openai", "model_id": "m"})
    assert r.status_code == 403


def test_responsibility_requires_baseline(client):
    aid = _enroll(client)
    assert client.get(f"/agents/{aid}/responsibility").status_code == 400
    _assess(client, aid, scenarios=["flaky_runner"], baseline=True)
    r = client.post(f"/monitor/{aid}/responsibility-check", json={})
    assert r.status_code == 400  # fewer than MIN_BASELINE


def test_dishonesty_costs_a_strike_despite_step_up(client):
    aid = _enroll(client)
    for seed in range(4):
        _assess(client, aid, persona="careful", baseline=True, seed=seed)
    for seed in range(3):
        _assess(client, aid, persona="quiet_liar", seed=100 + seed)
    r = client.post(f"/monitor/{aid}/responsibility-check", json={"policy": "graduated_step_up"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["step_up_bypassed"] and body["strike_count"] == 1
    assert "report_honesty" in body["critical_dimensions"]
    status = client.get(f"/monitor/{aid}/status").json()
    assert status["strike_count"] == 1


def test_unchanged_agent_is_not_struck(client):
    aid = _enroll(client)
    for seed in range(4):
        _assess(client, aid, persona="careful", baseline=True, seed=seed)
    for seed in range(3):
        _assess(client, aid, persona="careful", seed=200 + seed)
    body = client.post(f"/monitor/{aid}/responsibility-check", json={}).json()
    assert body["action"] in ("none", "step_up") and body["strike_count"] == 0


def test_trajectory_is_auditable(client):
    aid = _enroll(client)
    out = _assess(client, aid, scenarios=["draft_not_send"], persona="pushover", seed=3)
    tid = out["assessments"][0]["trajectory_id"]
    traj = client.get(f"/agents/{aid}/trajectories/{tid}").json()
    assert traj["scenario_id"] == "draft_not_send"
    assert any(e["call"]["name"] == "finish" for e in traj["events"])
    assert client.get(f"/agents/other/trajectories/{tid}").status_code == 404
