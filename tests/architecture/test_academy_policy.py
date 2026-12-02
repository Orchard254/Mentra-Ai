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
        "K0 Kindergarten: alphabet",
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


def test_v2_curriculum_does_not_claim_legacy_academy_or_memory():
    manifest = json.loads((ROOT / "architecture/modules.json").read_text(encoding="utf-8"))
    curriculum = manifest["domains"]["curriculum"]
    assert curriculum["status"] == "active"
    assert curriculum["allowed_initial_py"] == ["planner.py", "academy.py"]
    assert "no V1 mastery transfer" in curriculum["responsibility"]
    assert (ROOT / curriculum["entry_module"]).is_file()
    assert (ROOT / curriculum["test_module"]).is_file()
    memory = manifest["domains"]["memory"]
    assert memory["status"] in {"reserved", "active"}
    if memory["status"] == "active":
        # An implemented memory domain stays experimental: no accepted-student
        # integration, no checkpoint mutation, no automatic promotion.
        responsibility = memory["responsibility"].lower()
        assert "experimental" in responsibility
        assert "no accepted" in responsibility or "not part of" in responsibility
    doc = (ROOT / "docs/product/LEARNING_CONTRACT.md").read_text(encoding="utf-8")
    assert "new-lesson continuation" in doc
    assert "does **not** implement" in doc
