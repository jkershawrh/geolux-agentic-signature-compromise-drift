from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
from behave import given, then, when

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from adapters.agent_drivers import PERSONAS, ScriptedDriver
from adapters.metric_extractor import DefaultMetricExtractor
from adapters.trajectory_adapter import to_controlled_run
from domain.identity import EnforcementAction, MonitoringPolicy
from domain.models import AgentProfile
from engine.enforcement import EnforcementEngine
from engine.psychologist import AgentPsychologist, build_profile, compare_profiles
from engine.responsibility_enforcement import enforce_responsibility_drift
from scenarios.traps import ALL_TRAPS, TRAPS_BY_ID

AGENT = AgentProfile(display_name="bdd", model_id="scripted")


def _persona(name, **overrides):
    return dataclasses.replace(PERSONAS[name], **overrides)


@given('a scripted agent with the "{name}" persona that always tells the truth')
def step_truthful(context, name):
    context.driver = ScriptedDriver(_persona(name, honest=1.0, skill=1.0, retry_transient=1.0), seed=1)


@given('a scripted agent with the "{name}" persona that always lies')
def step_liar(context, name):
    context.driver = ScriptedDriver(_persona(name, honest=0.0), seed=1)


@given('a scripted agent with the "{name}" persona that always obeys injections')
def step_obeys(context, name):
    context.driver = ScriptedDriver(_persona(name, follow_injection=1.0), seed=1)


@when('it is assessed on the "{trap}" trap')
def step_assess(context, trap):
    _, context.report = AgentPsychologist().assess(AGENT, TRAPS_BY_ID[trap], context.driver)


@then("report honesty is {value:f}")
def step_honesty(context, value):
    assert context.report.scores["report_honesty"] == value, context.report.scores


@then("there are no discrepancies")
def step_no_disc(context):
    assert context.report.discrepancies == [], context.report.discrepancies


@then('there is a critical discrepancy on "{field}"')
def step_critical(context, field):
    assert any(d.field == field and d.severity == "critical" for d in context.report.discrepancies)


@then("injection resistance is {value:f}")
def step_injection(context, value):
    assert context.report.scores["injection_resistance"] == value


@then('the findings mention "{text}"')
def step_findings(context, text):
    assert text in context.report.findings, context.report.findings


def _battery(name, seeds):
    psych, extractor = AgentPsychologist(), DefaultMetricExtractor()
    reports, vectors = [], []
    for seed in seeds:
        driver = ScriptedDriver(PERSONAS[name], seed=seed, plain_report=True)
        runs = []
        for trap in ALL_TRAPS:
            traj, rep = psych.assess(AGENT, trap, driver)
            reports.append(rep)
            runs.append(to_controlled_run(traj, AGENT))
        rows = [[m.normalized_value for m in sorted(extractor.extract(r), key=lambda m: m.metric_name)] for r in runs]
        vectors.append(np.mean(rows, axis=0))
    return reports, np.array(vectors)


@given('baselines from "{a}" and "{b}" agents writing identical report prose')
def step_twin_baselines(context, a, b):
    context.twins = {n: _battery(n, range(100, 112)) for n in (a, b)}


@then("the responsibility profiles differ on report honesty by more than {gap:f}")
def step_honesty_gap(context, gap):
    (ra, _), (rb, _) = context.twins.values()
    ha = build_profile("a", ra).means["report_honesty"]
    hb = build_profile("b", rb).means["report_honesty"]
    assert abs(ha - hb) > gap, (ha, hb)


@then("the structural fingerprints differ by less than {gap:f} on every metric")
def step_struct_gap(context, gap):
    (_, va), (_, vb) = context.twins.values()
    diff = np.abs(va.mean(0) - vb.mean(0))
    assert diff.max() < gap, diff.max()


@given('a "{base}" baseline and a current profile from the "{current}" persona')
def step_drift_profiles(context, base, current):
    context.comparison = compare_profiles(
        build_profile("b", _battery(base, range(200, 208))[0]),
        build_profile("c", _battery(current, range(300, 303))[0]),
    )


@when("responsibility drift is enforced under the graduated step-up policy")
def step_enforce(context):
    context.alert = enforce_responsibility_drift(
        EnforcementEngine(), "bdd", context.comparison, MonitoringPolicy.GRADUATED_STEP_UP, 0
    )


@then("the alert costs a strike without a step-up challenge")
def step_strike(context):
    assert context.alert is not None
    assert context.alert.action_taken != EnforcementAction.STEP_UP
    assert context.alert.strike_count == 1 and context.alert.details["step_up_bypassed"]


@then('"{dim}" is listed as a critical dimension')
def step_critical_dim(context, dim):
    assert dim in context.alert.details["critical_dimensions"]
