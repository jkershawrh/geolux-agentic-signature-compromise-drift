"""Smoke test for the default local quickstart narrative."""

from scripts.pipeline_demo import run_demo


def test_mock_quickstart_reports_observed_outcomes(capsys):
    summary = run_demo()
    output = capsys.readouterr().out

    assert summary.baseline_assigned is True
    assert summary.nominal_checks == 5
    assert 0 <= summary.nominal_warnings <= summary.nominal_checks
    assert f"{summary.nominal_warnings} flagged" in output
    assert f"Policy suspended:   {summary.suspended}" in output
    assert "5 runs, no drift" not in output
    assert "not identity or compromise decisions" in output
