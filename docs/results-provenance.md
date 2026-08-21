# Results provenance and interpretation

This document separates the repository's runnable local behavior from results reported by
earlier external-model studies. It is a reading guide, not an independent replication.

## Evidence map

| Result shown in project materials | Reported scope | Repository path | Evidence bundled here | Interpretation |
|---|---|---|---|---|
| Embedding EER 3.6% ± 1.7% | Historical embedding evaluation; mean ± standard deviation over 20 bootstrap resamples | `scripts/embedding_validation.py`, `METHODOLOGY.md` | Analysis code and a separating-mock regression guard; no raw responses, embeddings, source hashes, or captured study output | A reported study result, not a quickstart result or confidence interval |
| Embedding ROC AUC 0.992 | Same historical embedding evaluation | `scripts/embedding_validation.py` | Analysis code; source evaluation artifacts are not bundled | A reported ranking result for that sampled evaluation, not a deployment guarantee |
| Single-run accuracy 93%; batch accuracy 100% | Historical sampled evaluation | `scripts/embedding_validation.py`, `RESEARCH.md` | Analysis code; source predictions and labels are not bundled | Observed evaluation values; do not use as per-request confidence |
| Fisher separation ratio 4.28 | Historical structural-metric study | `scripts/discriminability_study.py`, `RESEARCH.md` | Study code and static summary text | Descriptive result for that study population |
| Drift AUC 0.71 | Historical benchmark experiment | `scripts/asc_bench.py` | Benchmark code; captured source dataset and run output are not bundled | Preliminary reported result requiring workload-specific validation |
| Local pipeline output | Deterministic simulated responses on the current checkout | `scripts/pipeline_demo.py` | Fully runnable locally | Demonstrates control flow and known prompt sensitivity; does not reproduce results above |
| Web visualizations | Static values plus seeded illustrative geometry | `demo/src` | Fully runnable locally | Teaching aid only; not live inference or measured raw study scatter |

## Metric definitions

- **Equal Error Rate (EER)** is the operating point where false-accept and false-reject
  rates are equal. `100% - EER` is not general classification accuracy or an impostor
  detection rate.
- **ROC AUC** summarizes how a score ranks positive and negative examples across thresholds.
  It does not select an operating threshold or state the error rate in a new population.
- **3.6% ± 1.7%** is documented by this project as a bootstrap mean ± standard deviation
  across 20 resamples. It is not a reported 95% confidence interval.
- **Per-run accuracy** is an aggregate result on sampled labeled observations. It cannot be
  assigned as the confidence of an individual response.

## What can be reproduced locally

```bash
python -m pip install -e ".[dev]"
python scripts/pipeline_demo.py
python -m pytest tests/regression/test_embedding_headline_metrics.py -q
```

The first command path exercises the local structural-monitoring quickstart. The regression
test checks the embedding evaluation pipeline with a deliberately separating mock adapter.
Neither command independently reproduces the external-model measurements.

## What an independent replication needs

Before treating a study result as reproduced, capture and publish or securely retain:

1. Exact prompt and response records, labels, agent definitions, and sampling rules.
2. Model and embedding-model identifiers, versions, serving configuration, and dates.
3. Dependency lock or environment export, code commit, random seeds, and command line.
4. Source-file hashes and immutable output artifacts for scores, thresholds, folds, and
   bootstrap samples.
5. A predeclared enrollment/calibration/evaluation split with no shared observations.
6. Per-model and per-workload false-accept and false-reject results at the intended threshold.
7. Repeated evaluation across time, prompt families, approved changes, and adversarial cases.

## Citation guidance

When referencing these results, say “the project reports” and include the study scope and
evidence limitation. Do not describe the quickstart as validated across every listed model,
or describe an EER as percent correct.
