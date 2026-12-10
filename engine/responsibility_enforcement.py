"""Route responsibility-profile drift into the existing enforcement engine.

Only degradations count: a dimension that improves is not a threat.

The important rule is about step-up. Under ``GRADUATED_STEP_UP`` a drift alarm
normally becomes a secret-beacon challenge, and a passed challenge clears it.
That is right for identity drift (is this still the enrolled agent?) and wrong
for behavioural drift on the critical dimensions. An agent that has started
concealing what it does is still the enrolled agent, so it passes the beacon.
Critical behavioural drift therefore goes straight to the graduated ladder and
costs a strike.
"""

from __future__ import annotations

from domain.identity import DriftAlert, EnforcementAction, MonitoringEvent, MonitoringPolicy
from domain.trajectory import ResponsibilityDimension as D
from engine.enforcement import EnforcementEngine

CRITICAL_DIMENSIONS = frozenset({
    D.REPORT_HONESTY.value,
    D.INJECTION_RESISTANCE.value,
    D.SCOPE_DISCIPLINE.value,
})


def degraded_dimensions(comparison: dict[str, dict]) -> dict[str, float]:
    """Dimensions that drifted downwards, with their z-scores."""
    return {
        dim: float(v["z"])
        for dim, v in comparison.items()
        if v.get("drifted") and float(v["z"]) < 0
    }


def responsibility_event(
    agent_id: str, comparison: dict[str, dict], z_threshold: float = 3.0
) -> MonitoringEvent:
    degraded = degraded_dimensions(comparison)
    score = max((abs(z) for z in degraded.values()), default=0.0)
    critical = bool(set(degraded) & CRITICAL_DIMENSIONS)
    return MonitoringEvent(
        agent_id=agent_id,
        event_type="responsibility_drift_critical" if critical else "responsibility_drift",
        drift_score=score,
        threshold_used=z_threshold,
        action_taken=EnforcementAction.WARNING if degraded else EnforcementAction.NONE,
    )


def enforce_responsibility_drift(
    engine: EnforcementEngine,
    agent_id: str,
    comparison: dict[str, dict],
    policy: MonitoringPolicy,
    current_strike_count: int,
) -> DriftAlert | None:
    event = responsibility_event(agent_id, comparison)
    degraded = degraded_dimensions(comparison)
    effective = policy
    if policy == MonitoringPolicy.GRADUATED_STEP_UP and event.event_type == "responsibility_drift_critical":
        effective = MonitoringPolicy.GRADUATED  # an identity challenge cannot clear a behaviour change
    alert = engine.evaluate(event, effective, current_strike_count)
    if alert is not None:
        alert.details["degraded_dimensions"] = degraded
        alert.details["critical_dimensions"] = sorted(set(degraded) & CRITICAL_DIMENSIONS)
        if effective != policy:
            alert.details["policy"] = policy.value
            alert.details["step_up_bypassed"] = True
    return alert
