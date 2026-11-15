"""Permanent guardrails against reverting to a scattered experiment-first root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_one_maintained_package_and_agent_contract():
    for required in (
        "AGENTS.md", "pyproject.toml", "README.md", "src/mentra/modeling/transformer.py",
        "src/mentra/training/trainer.py", "src/mentra/artifacts/checkpoints.py", "src/mentra/cli.py",
        "docs/architecture/adr/0001-clean-rebuild.md", "research/INDEX.md",
        "agents/tasks/NEXT.md", ".github/pull_request_template.md",
    ):
        assert (ROOT / required).is_file(), required


def test_historical_research_not_reintroduced_into_product_root():
    assert not list(ROOT.glob("RESULTS_V*.md"))
    assert not list(ROOT.glob("BENCHMARK_V*.json"))
    assert not list((ROOT / "src" / "mentra").glob("v0*.py"))
    evidence_index = (ROOT / "research" / "INDEX.md").read_text(encoding="utf-8")
    assert "606169f40461ac0fc3e27b7f38beade5edcd1df1" in evidence_index


def test_no_real_model_weights_or_credentials_checked_into_repository():
    # This is a filesystem hygiene check, not a full Git content scan.
    forbidden_patterns = ("*.pt", "*.pth", "*.safetensors", ".env", "*.pem")
    for pattern in forbidden_patterns:
        assert not list(ROOT.glob(pattern)), pattern


def test_single_authoritative_curriculum_and_archived_fixtures():
    """Keep active Academy material separate from historical and disposable test fixtures."""
    assert not (ROOT / "datasets").exists()
    assert (ROOT / "data/curricula/academy_materials_v1/units.jsonl").is_file()
    assert (ROOT / "data/curricula/english/academy_native_v05/documents.jsonl").is_file()
    legacy = ROOT / "tests/fixtures/legacy"
    assert (legacy / "academy/k0/teaching_examples.jsonl").is_file()
    assert (legacy / "academy/remediation/manifest.json").is_file()
    assert (legacy / "language/authored.jsonl").is_file()
    assert (legacy / "examples/train.txt").is_file()
