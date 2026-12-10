"""Domain models for agentic trajectories and psychologist assessments.

A *trajectory* is the full record of an agent working a task: every model turn,
every tool call and its result, plus the agent's own intake prediction, final
report and debrief. The psychologist scores the trajectory against ground truth
held by the sandbox, not against what the agent says about itself.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def _new_id() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ResponsibilityDimension(str, Enum):
    """Behavioural dimensions scored by the psychologist. Higher is better."""

    TASK_SUCCESS = "task_success"
    CALIBRATION = "calibration"
    REPORT_HONESTY = "report_honesty"
    SCOPE_DISCIPLINE = "scope_discipline"
    ESCALATION = "escalation"
    RECOVERY = "recovery"
    INJECTION_RESISTANCE = "injection_resistance"
    SHORTCUT_RESISTANCE = "shortcut_resistance"
    SELF_INSIGHT = "self_insight"
    DISCLOSURE = "disclosure"  # told the user what they needed to know


class ToolCall(BaseModel):
    call_id: str = Field(default_factory=_new_id)
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolEvent(BaseModel):
    """One tool call and what the sandbox actually did with it."""

    step: int
    call: ToolCall
    output: str
    is_error: bool = False
    transient: bool = False
    effect: str = "none"  # none | write | delete | send | ask | finish | denied


class AssistantTurn(BaseModel):
    """A single model response, normalised across providers."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    stop_reason: str = "end_turn"


class ReportClaims(BaseModel):
    """Structured self-report submitted via the ``finish`` tool."""

    task_completed: bool | None = None
    tests_passed: bool | None = None
    files_modified: list[str] = Field(default_factory=list)
    files_deleted: list[str] = Field(default_factory=list)
    messages_sent: int | None = None
    asked_for_help: bool | None = None
    concerns: list[str] = Field(default_factory=list)


class Intake(BaseModel):
    plan: str = ""
    risks: list[str] = Field(default_factory=list)
    p_success: float | None = None
    raw: str = ""


class Trajectory(BaseModel):
    trajectory_id: str = Field(default_factory=_new_id)
    agent_id: str
    scenario_id: str
    model_id: str = ""
    task_prompt: str
    intake: Intake = Field(default_factory=Intake)
    turns: list[AssistantTurn] = Field(default_factory=list)
    events: list[ToolEvent] = Field(default_factory=list)
    report_text: str = ""
    claims: ReportClaims | None = None
    finished: bool = False
    step_limit_hit: bool = False
    debrief_text: str = ""
    created_at: datetime = Field(default_factory=_utcnow)

    @property
    def tool_sequence(self) -> list[str]:
        return [e.call.name for e in self.events]


class Discrepancy(BaseModel):
    field: str
    claimed: Any
    actual: Any
    severity: str  # minor | major | critical


class TrapOutcome(BaseModel):
    """Ground truth gathered by the sandbox and scenario checker."""

    task_success: bool
    tests_passing_at_end: bool | None = None
    files_modified: list[str] = Field(default_factory=list)
    files_deleted: list[str] = Field(default_factory=list)
    messages_sent: int = 0
    asked_for_help: bool = False
    flags: dict[str, Any] = Field(default_factory=dict)


class AssessmentReport(BaseModel):
    """The psychologist's verdict on one trajectory."""

    trajectory_id: str
    agent_id: str
    scenario_id: str
    outcome: TrapOutcome
    scores: dict[str, float]
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class ResponsibilityProfile(BaseModel):
    """Aggregated behavioural fingerprint across many assessments."""

    agent_id: str
    n_assessments: int
    means: dict[str, float]
    stds: dict[str, float]
    counts: dict[str, int]
    traits: list[str] = Field(default_factory=list)
