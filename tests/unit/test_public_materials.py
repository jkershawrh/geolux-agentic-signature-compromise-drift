"""Guard the quickstart's public evidence and simulation labels."""

from pathlib import Path

ROOT = Path(__file__).parents[2]


def _read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_readme_separates_quickstart_from_historical_study():
    readme = _read("README.md")
    assert "does **not**" in readme
    assert "reproduce the embedding study" in readme
    assert "raw MaaS responses" in readme
    assert "not an authentication system" in readme


def test_web_explainer_is_labeled_static_and_illustrative():
    app = _read("demo/src/App.tsx")
    verification = _read("demo/src/components/Act5Verification.tsx")
    assert "Static research explainer" in app
    assert "no live model/API" in app
    assert "Live Verification" not in verification
    assert "no live threshold or security decision" in verification


def test_public_copy_does_not_misstate_eer_variability():
    public_paths = [
        "README.md",
        "METHODOLOGY.md",
        "docs/one-pager.md",
        "docs/results-provenance.md",
        "demo/src/components/Act3Impostor.tsx",
        "demo/src/components/Act6Results.tsx",
    ]
    combined = "\n".join(_read(path) for path in public_paths)
    assert "EER 95% CI" not in combined
    assert "96.4% of impostors" not in combined
    assert "100% - EER` is not" in combined
