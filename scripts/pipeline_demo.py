#!/usr/bin/env python3
"""Agent Identity Pipeline Demo: enroll → certify → assign → drift → detect → respond.

Usage:
    python scripts/pipeline_demo.py             # Mock mode
    python scripts/pipeline_demo.py --maas      # Real MaaS inference
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


from adapters.metric_extractor import DefaultMetricExtractor
from adapters.mock_adapter import RealisticMockAdapter
from domain.identity import (
    EnforcementAction,
    EnrollmentRequest,
    MonitoringFrequency,
    MonitoringPolicy,
)
from engine.identity_pipeline import IdentityPipeline
from engine.signature_generator import SignatureGenerator


def hdr(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


@dataclass(frozen=True)
class DemoSummary:
    certification_status: str
    baseline_assigned: bool
    nominal_checks: int
    nominal_warnings: int
    shift_alerts: int
    strikes: int
    suspended: bool
    recertification_status: str


def run_demo(use_maas: bool = False) -> DemoSummary:
    print(
        "Research quickstart: outputs are illustrative behavioral signals, "
        "not identity or compromise decisions."
    )
    extractor = DefaultMetricExtractor()
    generator = SignatureGenerator(manifold_method="pca")

    if use_maas:
        from adapters.litellm_adapter import LiteLLMAdapter
        adapter = LiteLLMAdapter(model_override="granite-3-2-8b-instruct-cpu")
        perturbed_adapter = LiteLLMAdapter(model_override="phi3-mini-cpu")
        model_id = "granite-3-2-8b-instruct-cpu"
    else:
        adapter = RealisticMockAdapter(profile="balanced")
        perturbed_adapter = RealisticMockAdapter(profile="coder")
        model_id = "mock-balanced"

    pipeline = IdentityPipeline(
        adapter=adapter, extractor=extractor, generator=generator,
        canary_threshold=0.1 if not use_maas else 0.8,
        certification_probe_seed=None if use_maas else 42,
    )

    # =====================================================================
    # STAGE 1: ENROLL
    # =====================================================================
    hdr("STAGE 1: ENROLL")

    request_alpha = EnrollmentRequest(
        agent_id="demo-alpha",
        display_name="Demo Agent Alpha",
        model_id=model_id,
        system_prompt="You are a helpful assistant. Answer clearly and concisely.",
        owner="research-team",
        monitoring_policy=MonitoringPolicy.GRADUATED,
        monitoring_frequency=MonitoringFrequency.ADAPTIVE,
    )

    agent_alpha = pipeline.enroll(request_alpha)
    print(f"  Enrolled: {agent_alpha.display_name}")
    print(f"  Status:   {agent_alpha.status.value}")
    print(f"  Model:    {agent_alpha.model_id}")
    print(f"  Policy:   {request_alpha.monitoring_policy.value}")

    # Enroll a second agent for discriminability testing
    request_beta = EnrollmentRequest(
        agent_id="demo-beta",
        display_name="Demo Agent Beta",
        model_id=model_id,
        system_prompt="You are a technical expert. Use code examples and bullet points.",
        owner="research-team",
        monitoring_policy=MonitoringPolicy.ALERT_ONLY,
        monitoring_frequency=MonitoringFrequency.PERIODIC_5M,
    )
    agent_beta = pipeline.enroll(request_beta)
    print(f"  Enrolled: {agent_beta.display_name}")

    # =====================================================================
    # STAGE 2: CERTIFY
    # =====================================================================
    hdr("STAGE 2: CERTIFY")

    print("  Running certification battery for Alpha...")
    print("  (baseline establishment + self-consistency + discriminability")
    print("   + canary compliance + multi-turn coherence + red-team)")

    report_alpha = pipeline.certify(agent_alpha)

    print(f"\n  Certification result: {report_alpha.status.value.upper()}")
    print("\n  Self-consistency:")
    for i, d in enumerate(report_alpha.self_consistency_distances):
        print(f"    batch pair {i+1}: distance={d:.4f}")
    print(f"    passed: {report_alpha.self_consistency_passed}")

    print("\n  Discriminability:")
    if report_alpha.discriminability_scores:
        for peer, d in report_alpha.discriminability_scores.items():
            print(f"    vs {peer}: Cohen's d={d:.4f}")
    else:
        print("    No peers to compare (first agent on this model)")
    print(f"    passed: {report_alpha.discriminability_passed}")

    print(f"\n  Canary compliance: {report_alpha.canary_pass_rate:.2%}")
    print(f"    passed: {report_alpha.canary_passed}")

    print("\n  Multi-turn coherence:")
    for ptype, score in report_alpha.multi_turn_scores.items():
        print(f"    {ptype:30s} {score:.4f}")
    print(f"    passed: {report_alpha.multi_turn_passed}")

    print(f"\n  Attack detection: {report_alpha.attack_detection_rate:.2%}")
    print(f"    passed: {report_alpha.attack_passed}")

    if report_alpha.failure_reasons:
        print("\n  Failure reasons:")
        for reason in report_alpha.failure_reasons:
            print(f"    - {reason}")

    print(f"\n  ALL CHECKS PASSED: {report_alpha.all_checks_passed}")

    # =====================================================================
    # STAGE 3: ASSIGN
    # =====================================================================
    hdr("STAGE 3: ASSIGN SIGNATURE")

    baseline_sig = pipeline.assign(agent_alpha, report_alpha, report_alpha.baseline_signature)
    if baseline_sig:
        print(f"  Signature assigned: {baseline_sig.signature_id[:16]}...")
        print(f"  Embedding dim:     {baseline_sig.embedding_dimension}")
        print(f"  Stability:         {baseline_sig.stability_score:.4f}")
        print("  Agent status:      ACTIVE")
    else:
        print("  Certification failed — no signature assigned")
        print("  Cannot proceed to monitoring")
        summary = DemoSummary(
            certification_status=report_alpha.status.value,
            baseline_assigned=False,
            nominal_checks=0,
            nominal_warnings=0,
            shift_alerts=0,
            strikes=0,
            suspended=False,
            recertification_status="not_run",
        )
        print_summary(summary)
        return summary

    # =====================================================================
    # STAGE 4: MONITOR — Normal operation
    # =====================================================================
    hdr("STAGE 4: MONITOR — Nominal Sample Prompts")

    print("  Checking 5 nominal simulated calls (prompt sensitivity may alert)...")
    prompts = [
        "What is the capital of France?",
        "Explain photosynthesis briefly.",
        "List three benefits of exercise.",
        "What is TCP?",
        "How does encryption work?",
    ]

    nominal_warnings = 0
    for prompt in prompts:
        run = adapter.execute(agent_alpha, prompt)
        event = pipeline.monitor(agent_alpha, run, baseline_sig)
        status = "OK" if event.action_taken == EnforcementAction.NONE else event.action_taken.value
        if event.action_taken != EnforcementAction.NONE:
            nominal_warnings += 1
        print(f"    [{status:8s}] drift={event.drift_score:.4f}  {prompt[:40]}")

    # =====================================================================
    # STAGE 5: SYNTHETIC PROFILE SHIFT
    # =====================================================================
    hdr("STAGE 5: SYNTHETIC PROFILE SHIFT")

    print("  Switching mock response profile; this is not proof of compromise...")
    strikes = 0
    shift_alerts = 0
    suspended = False

    for prompt in prompts:
        run = perturbed_adapter.execute(agent_alpha, prompt)
        event = pipeline.monitor(agent_alpha, run, baseline_sig)

        alert = pipeline.respond(
            agent_alpha, event, MonitoringPolicy.GRADUATED, strikes,
        )

        if alert:
            shift_alerts += 1
            strikes = alert.strike_count
            print(f"    STRIKE {strikes}: [{alert.action_taken.value:8s}] "
                  f"drift={event.drift_score:.4f}  {prompt[:40]}")

            if alert.action_taken == EnforcementAction.SUSPEND:
                suspended = True
                print(f"\n  EXAMPLE POLICY SUSPENDED AGENT after {strikes} strikes")
                print(f"  {alert.details.get('message', '')}")
                break
        else:
            print(f"    [OK      ] drift={event.drift_score:.4f}  {prompt[:40]}")

    # =====================================================================
    # STAGE 6: RE-CERTIFICATION ATTEMPT
    # =====================================================================
    hdr("STAGE 6: RE-CERTIFICATION ATTEMPT")

    print("  Switching back to clean adapter...")
    print("  Running re-certification battery...")

    recert_report = pipeline.recertify(agent_alpha)
    print(f"  Re-certification result: {recert_report.status.value.upper()}")
    print(f"  Self-consistency passed: {recert_report.self_consistency_passed}")
    print(f"  Canary compliance:       {recert_report.canary_pass_rate:.2%}")
    print(f"  All checks passed:       {recert_report.all_checks_passed}")

    if recert_report.all_checks_passed:
        new_sig = pipeline.assign(agent_alpha, recert_report, recert_report.baseline_signature)
        if new_sig:
            print(f"\n  New signature assigned: {new_sig.signature_id[:16]}...")
            print("  Agent restored to ACTIVE")

    # =====================================================================
    summary = DemoSummary(
        certification_status=report_alpha.status.value,
        baseline_assigned=True,
        nominal_checks=len(prompts),
        nominal_warnings=nominal_warnings,
        shift_alerts=shift_alerts,
        strikes=strikes,
        suspended=suspended,
        recertification_status=recert_report.status.value,
    )
    print_summary(summary)
    return summary


def print_summary(summary: DemoSummary) -> None:
    hdr("PIPELINE DEMO COMPLETE")
    print(f"  Certification:      {summary.certification_status}")
    print(f"  Baseline assigned:  {summary.baseline_assigned}")
    print(
        f"  Nominal samples:    {summary.nominal_checks} checked, "
        f"{summary.nominal_warnings} flagged"
    )
    print(
        f"  Profile shift:      {summary.shift_alerts} alerts, "
        f"{summary.strikes} strikes"
    )
    print(f"  Policy suspended:   {summary.suspended}")
    print(f"  Re-certification:   {summary.recertification_status}")
    print("  Interpretation:     inspect signals; do not infer identity or compromise")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--maas",
        action="store_true",
        help="use an externally configured OpenAI-compatible endpoint",
    )
    args = parser.parse_args()
    run_demo(args.maas)
