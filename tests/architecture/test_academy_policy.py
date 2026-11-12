"""Guard the owner-approved Mentra Academy mission against instruction drift.

These are repository-policy tests, NOT evidence of actual neural learning.
The K0/K1 model training/evaluation suite must be implemented separately.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "docs/product/LEARNING_CONTRACT.md"


def test_academy_owner_contract_is_readable_and_authoritative():
    text = CONTRACT.read_text(encoding="utf-8")
    for requirement in (
        "one project-owned neural student",
        "K0 Kindergarten: relational foundations before alphabet",
        "K1: blending",
        "K2: meanings and relations",
        "same student",
        "retention",
        "INCONCLUSIVE_PRETRAIN",
    ):
        assert requirement.lower() in text.lower(), requirement


def test_all_ai_agent_entrypoints_link_contract():
    for entrypoint in (
        "README.md",
        "AGENTS.md",
        ".github/copilot-instructions.md",
        ".github/pull_request_template.md",
        ".github/ISSUE_TEMPLATE/agent-task.yml",
        "agents/tasks/NEXT.md",
        "docs/engineering/WORKFLOW.md",
    ):
        text = (ROOT / entrypoint).read_text(encoding="utf-8")
        assert "LEARNING_CONTRACT.md" in text, entrypoint


def test_machine_program_makes_same_student_lesson_training_mandatory():
    program = json.loads((ROOT / "agents/program.json").read_text(encoding="utf-8"))
    rules = program["gate_rules"]
    assert rules["authoritative_learning_contract"] .startswith(
        "docs/product/LEARNING_CONTRACT.md"
    )
    assert "same" in rules["lesson_progression"].lower()
    assert "k0" in rules["first_academy_exam"].lower()
    g01 = next(g for g in program["gates"] if g["id"] == "G01")
    first = next(w for w in g01["work_items"] if w["id"] == "G01.1")
    second = next(w for w in g01["work_items"] if w["id"] == "G01.2")
    assert "k0" in first["title"].lower()
    assert "same-weight" in second["acceptance_artifact"].lower()
    assert any("k0" in evidence.lower() for evidence in g01["evidence"])


def test_undeveloped_academy_modules_are_not_mislabeled_as_working():
    manifest = json.loads((ROOT / "architecture/modules.json").read_text(encoding="utf-8"))
    assert manifest["domains"]["curriculum"]["status"] == "active"
    assert manifest["domains"]["curriculum"]["allowed_initial_py"] == ["planner.py"]
    assert manifest["domains"]["memory"]["status"] == "reserved"
    doc = (ROOT / "docs/product/LEARNING_CONTRACT.md").read_text(encoding="utf-8")
    assert "new-lesson continuation" in doc
    assert "does **not** implement" in doc
def test_novice_readiness_is_protected_across_repo_policy_entrypoints():
    plan = json.loads((ROOT / "datasets/academy/foundation/lessons.json").read_text(encoding="utf-8"))
    assert plan["schema"] == "mentra.academy-prerequisite-plan.v1"
    assert [x["id"] for x in plan["stages"]] == [
        "K0.P0", "K0.P1", "K0.P2", "K0.P3", "K0.P4",
        "K0.A0", "K0.A1", "K0.A2", "K1"
    ]
    for name in ("AGENTS.md", "docs/product/LEARNING_CONTRACT.md",
                 ".github/pull_request_template.md", "docs/engineering/WORKFLOW.md"):
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "K0.P0" in content and "K0.P1" in content and "K0.A2" in content, name
    assert "novice_instruction_readiness" in json.loads(
        (ROOT / "agents/program.json").read_text(encoding="utf-8")
    )["gate_rules"]
