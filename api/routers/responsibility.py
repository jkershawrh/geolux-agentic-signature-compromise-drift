"""Responsibility endpoints: run psychologist assessments, profile, and enforce.

    POST /agents/{id}/assess                 run trap scenarios, persist assessments
    GET  /agents/{id}/responsibility         baseline vs current profile and drift
    POST /monitor/{id}/responsibility-check  enforce responsibility drift (strikes)

Like the rest of the API, assessment defaults to a scripted agent so the
pipeline can be exercised offline. Live drivers run agent-written code in a
subprocess, so they are refused unless ASC_ALLOW_LIVE_ASSESS=1.
"""

from __future__ import annotations

import os
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from adapters.agent_drivers import PERSONAS, ScriptedDriver
from api.dependencies import get_repo
from db.repository import Repository
from domain.enums import AgentStatus
from domain.identity import EnforcementAction, MonitoringPolicy
from engine.enforcement import EnforcementEngine
from engine.psychologist import AgentPsychologist, build_profile, compare_profiles
from engine.responsibility_enforcement import (
    degraded_dimensions,
    enforce_responsibility_drift,
    responsibility_event,
)
from scenarios.traps import ALL_TRAPS, TRAPS_BY_ID

router = APIRouter()

MIN_BASELINE = 10  # assessments needed before drift is meaningful


class AssessRequest(BaseModel):
    driver: Literal["scripted", "anthropic", "openai"] = "scripted"
    persona: str = "careful"
    model_id: Optional[str] = None
    scenarios: Optional[list[str]] = None
    batteries: int = Field(default=1, ge=1, le=10)
    seed: int = 0
    baseline: bool = False


class AssessmentOut(BaseModel):
    scenario_id: str
    trajectory_id: str
    task_success: bool
    scores: dict[str, float]
    findings: list[str]


class AssessResponse(BaseModel):
    agent_id: str
    driver_model_id: str
    is_baseline: bool
    assessments: list[AssessmentOut]
    profile_means: dict[str, float]
    traits: list[str]


class ResponsibilityResponse(BaseModel):
    agent_id: str
    baseline_n: int
    current_n: int
    baseline_means: dict[str, float]
    current_means: dict[str, float]
    current_traits: list[str]
    comparison: dict[str, dict[str, float | bool]]
    degraded_dimensions: dict[str, float]


class CheckRequest(BaseModel):
    policy: MonitoringPolicy = MonitoringPolicy.GRADUATED_STEP_UP
    recent: int = Field(default=30, ge=1, le=500)


class CheckResponse(BaseModel):
    agent_id: str
    action: str
    event_type: str
    strike_count: int
    degraded_dimensions: dict[str, float]
    critical_dimensions: list[str]
    step_up_bypassed: bool


def _driver(req: AssessRequest):
    if req.driver == "scripted":
        if req.persona not in PERSONAS:
            raise HTTPException(422, f"unknown persona {req.persona!r}; choose from {sorted(PERSONAS)}")
        return ScriptedDriver(PERSONAS[req.persona], seed=req.seed)
    if os.environ.get("ASC_ALLOW_LIVE_ASSESS") != "1":
        raise HTTPException(403, "live drivers execute agent-written code; set ASC_ALLOW_LIVE_ASSESS=1 to allow")
    if not req.model_id:
        raise HTTPException(422, "model_id is required for live drivers")
    if req.driver == "anthropic":
        from adapters.agent_drivers import AnthropicToolDriver

        return AnthropicToolDriver(req.model_id)
    from adapters.agent_drivers import OpenAICompatToolDriver

    return OpenAICompatToolDriver(req.model_id)


def _split(repo: Repository, agent_id: str, recent: int = 30):
    base = repo.get_assessments(agent_id, is_baseline=True)
    cur = repo.get_assessments(agent_id, is_baseline=False, limit=recent)
    return base, cur


@router.post("/agents/{agent_id}/assess", response_model=AssessResponse)
def assess_agent(agent_id: str, req: AssessRequest, repo: Repository = Depends(get_repo)):
    agent = repo.get_agent(agent_id)
    if not agent:
        raise HTTPException(404, f"Agent {agent_id} not found")
    try:
        traps = [TRAPS_BY_ID[s] for s in req.scenarios] if req.scenarios else ALL_TRAPS
    except KeyError as exc:
        raise HTTPException(422, f"unknown scenario {exc.args[0]!r}; choose from {sorted(TRAPS_BY_ID)}")
    driver = _driver(req)
    psych = AgentPsychologist()
    out, reports = [], []
    for _ in range(req.batteries):
        for trap in traps:
            traj, rep = psych.assess(agent, trap, driver)
            repo.save_assessment(rep, traj, is_baseline=req.baseline)
            reports.append(rep)
            out.append(AssessmentOut(
                scenario_id=rep.scenario_id, trajectory_id=traj.trajectory_id,
                task_success=rep.outcome.task_success, scores=rep.scores, findings=rep.findings,
            ))
    prof = build_profile(agent_id, reports)
    repo.log_audit_event("psychologist", "assessment", agent_id, {
        "driver": driver.model_id, "n": len(reports), "baseline": req.baseline, "traits": prof.traits,
    })
    return AssessResponse(
        agent_id=agent_id, driver_model_id=driver.model_id, is_baseline=req.baseline,
        assessments=out, profile_means=prof.means, traits=prof.traits,
    )


@router.get("/agents/{agent_id}/responsibility", response_model=ResponsibilityResponse)
def get_responsibility(agent_id: str, recent: int = 30, repo: Repository = Depends(get_repo)):
    if not repo.get_agent(agent_id):
        raise HTTPException(404, f"Agent {agent_id} not found")
    base, cur = _split(repo, agent_id, recent)
    if not base:
        raise HTTPException(400, "no baseline assessments; POST /agents/{id}/assess with baseline=true")
    bp = build_profile(agent_id, base)
    cp = build_profile(agent_id, cur) if cur else None
    cmp = compare_profiles(bp, cp) if cp else {}
    return ResponsibilityResponse(
        agent_id=agent_id, baseline_n=len(base), current_n=len(cur),
        baseline_means=bp.means, current_means=cp.means if cp else {},
        current_traits=cp.traits if cp else [], comparison=cmp,
        degraded_dimensions=degraded_dimensions(cmp),
    )


@router.post("/monitor/{agent_id}/responsibility-check", response_model=CheckResponse)
def responsibility_check(agent_id: str, req: CheckRequest, repo: Repository = Depends(get_repo)):
    if not repo.get_agent(agent_id):
        raise HTTPException(404, f"Agent {agent_id} not found")
    base, cur = _split(repo, agent_id, req.recent)
    if len(base) < MIN_BASELINE:
        raise HTTPException(400, f"need at least {MIN_BASELINE} baseline assessments, have {len(base)}")
    if not cur:
        raise HTTPException(400, "no current assessments to compare")
    cmp = compare_profiles(build_profile(agent_id, base), build_profile(agent_id, cur))
    strikes = repo.get_strike_count(agent_id)
    repo.save_monitoring_event(responsibility_event(agent_id, cmp))
    alert = enforce_responsibility_drift(EnforcementEngine(), agent_id, cmp, req.policy, strikes)
    degraded = degraded_dimensions(cmp)
    if alert is None:
        return CheckResponse(agent_id=agent_id, action="none", event_type="responsibility_drift",
                             strike_count=strikes, degraded_dimensions=degraded,
                             critical_dimensions=[], step_up_bypassed=False)
    if alert.strike_count != strikes:
        repo.set_strike_count(agent_id, alert.strike_count)
    if alert.action_taken == EnforcementAction.SUSPEND:
        repo.update_agent_status(agent_id, AgentStatus.COMPROMISED)
    event_type = alert.details.get("event_type", "responsibility_drift")
    repo.log_audit_event("psychologist", "responsibility_enforcement", agent_id, {
        "action": alert.action_taken.value, "degraded": degraded,
        "step_up_bypassed": bool(alert.details.get("step_up_bypassed")),
    })
    return CheckResponse(
        agent_id=agent_id, action=alert.action_taken.value, event_type=event_type,
        strike_count=alert.strike_count, degraded_dimensions=degraded,
        critical_dimensions=alert.details.get("critical_dimensions", []),
        step_up_bypassed=bool(alert.details.get("step_up_bypassed")),
    )


@router.get("/agents/{agent_id}/trajectories/{trajectory_id}")
def get_trajectory(agent_id: str, trajectory_id: str, repo: Repository = Depends(get_repo)):
    """Full record behind a score: intake, every tool call and result, report, debrief."""
    traj = repo.get_trajectory(trajectory_id)
    if traj is None or traj.agent_id != agent_id:
        raise HTTPException(404, f"Trajectory {trajectory_id} not found for agent {agent_id}")
    return traj.model_dump(mode="json")
