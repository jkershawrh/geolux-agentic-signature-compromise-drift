# Behavioral telemetry for AI-agent drift: research quickstart

## The question

An AI service can remain available while its responses change. Infrastructure metrics may
stay green while a prompt, model, tool set, workload, or serving configuration shifts. This
quickstart explores whether response telemetry can provide a useful supplemental signal.

## What the quickstart does

```text
simulated response
  -> extract 36 structural and semantic metrics
  -> group them into 9 dimensions
  -> compare with a local baseline
  -> show which dimensions shifted
  -> exercise an example warning/throttle/suspend policy
```

The default path is local and deterministic. It requires no model account and makes no live
model calls. A FastAPI interface and static React explainer are included.

## What it does not do

- It does not authenticate a model, process, caller, or workload.
- It does not establish that a drift alert represents compromise.
- It does not reproduce the project's external-model embedding study.
- It is not calibrated for a new application and must not make automated security decisions.

Prompt content materially affects structural metrics, so nominal quickstart calls can alert.
That makes workload-specific calibration and human review essential.

## Reported research snapshot

The project documents a historical controlled embedding evaluation that reported EER
3.6% ± 1.7% (bootstrap mean ± standard deviation over 20 resamples) and ROC AUC 0.992.
`100% - EER` is not percent correct. The project also reports 93% single-run and 100% batch
accuracy on sampled evaluation data; neither value is confidence for an individual request.

The source responses, embeddings, dataset hashes, environment snapshot, and captured study
outputs are not bundled. See `docs/results-provenance.md` before using or citing a result.

## Try it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/pipeline_demo.py
```

## Applying the idea elsewhere

Use representative real prompts, split calibration from evaluation, measure both false
accepts and false rejects, and re-evaluate after model or prompt changes. Begin with alerting
and human review. Add enforcement only after independent validation and a tested recovery
path.

This repository currently has no license, so do not assume permission to redistribute or
incorporate it into another project.
