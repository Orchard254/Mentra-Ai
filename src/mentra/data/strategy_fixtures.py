"""Original strategy-learning engineering examples; never official KICD exams."""
from __future__ import annotations

import json
from pathlib import Path

from .lessons import PARTITIONS, SCHEMA
from ..curriculum.strategies import PHASES

PROVENANCE = {
    "source": "Mentra originally authored discovery-strategy engineering fixture",
    "license": "CC0-1.0",
    "verified": True,
    "authorized": True,
}
PHASE_TEXT = (
    "Read all the terms.",
    "Inspect neighboring gaps and ratios.",
    "Suggest a repeated step or multiplier.",
    "Test the proposed rule on every pair.",
    "Use a rule that fits to extend the series.",
)


def sequence(kind: str, partition_index: int, variant: int) -> tuple[list[int], int]:
    """No question or numerical answer is reused between any two partitions."""
    start = 2 + partition_index * 3 + variant
    change = 2 + partition_index + variant
    if kind == "add":
        terms = [start + i * change for i in range(4)]
        answer = start + 4 * change
    elif kind == "multiply":
        factor = 2 + partition_index % 3 + variant
        terms = [start * (factor ** i) for i in range(4)]
        answer = start * (factor ** 4)
    else:
        raise ValueError(f"unknown sequence family {kind}")
    return terms, answer


def example(partition: str, partition_index: int, kind: str, variant: int, target: str) -> dict:
    terms, answer = sequence(kind, partition_index, variant)
    series = ", ".join(map(str, terms))
    problem = (
        f"Study the sequence {series}. What number comes next? Reply with the number."
        if target == "solution" else
        f"Study the sequence {series}. To check its rule, which should you compare: differences or ratios? "
        "Reply with one word."
    )
    expected = str(answer) if target == "solution" else ("differences" if kind == "add" else "ratios")
    explanation = ("Look for the same gap." if kind == "add" else "Look for the same multiplier.")
    if target == "strategy":
        explanation = "Compare neighboring values and test which relationship stays fixed."
    steps = [{"phase": phase, "text": step} for phase, step in zip(PHASES, PHASE_TEXT)]
    unique = f"discovery/{partition}/{kind}/{variant}/{target}"
    return {
        "id": unique,
        "skill": "pattern-discovery",
        "problem": problem,
        "answer": expected,
        "evaluator": "numeric" if target == "solution" else "casefold",
        "explanation": explanation,
        "hints": [
            {"level": 1, "text": "Attend to every term."},
            {"level": 2, "text": "Look at neighboring terms."},
            {"level": 3, "text": "Check the same rule each time."},
            {"level": 4, "text": "Review the worked calculation."},
        ],
        "worked_steps": [
            f"Compare {terms[0]}, {terms[1]}, and {terms[2]}.",
            f"Continue the verified {kind} pattern.",
        ],
        "illustration": series,
        "difficulty": 1.0,
        "family": kind,
        "template": f"discovery/{partition}/{kind}/{target}",
        "generation_group": f"discovery/{partition}/{kind}/{target}",
        "source_group": f"discovery/{partition}/{kind}/{target}",
        "language": "en",
        "subject": "mathematics",
        "concepts": ["sequence", "rule-testing", "verification"],
        "provenance": PROVENANCE,
        "strategy": {
            "id": "compare-test-predict",
            "target": target,
            "steps": steps,
            "review_phase": "compare" if target == "strategy" else "verify",
        },
    }


def write_strategy_fixtures(root: str | Path) -> Path:
    """Produce executable native V2 lesson files with separate held-out groups."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": SCHEMA,
        "id": "engineering/strategy-pattern-discovery",
        "version": 1,
        "title": "Compare, test, predict (engineering only)",
        "stage": "foundational-patterns",
        "grade": "engineering",
        "subject": "mathematics",
        "language": "en",
        "skill": "pattern-discovery",
        "objectives": ["Solve a number sequence", "Choose and justify a discovery strategy"],
        "prerequisites": [],
        "concept": "Observe, compare, hypothesize, verify, apply.",
        "modality": "text",
        "input_format": "short number sequence",
        "answer_format": "numeric result or named comparison method",
        "data": {partition: f"{partition}.jsonl" for partition in PARTITIONS},
        "training": {
            "steps": 2, "batch_size": 2, "gradient_accumulation": 1,
            "learning_rate": 0.001, "clip_norm": 1.0,
            "optimizer_policy": "reset", "max_seconds": 300.0,
        },
        "hint_policy": {
            "max_level": 3, "attempts_per_level": 1,
            "max_attempts": 5, "diagnostic_feedback": False,
        },
        "replay": {"fraction": 0.15},
        "evaluation": {"max_new_tokens": 24},
        "graduation": {
            "transfer": 0.0, "examination": 0.0, "retention": 0.0,
            "max_retention_drop": 1.0, "per_family": {},
        },
        "strategy_learning": {
            "id": "compare-test-predict",
            "required_targets": ["solution", "strategy"],
            "minimum_transfer": 1.0, "minimum_examination": 1.0,
        },
        "provenance": PROVENANCE,
        "engineering_only": True,
    }
    for index, partition in enumerate(PARTITIONS):
        rows = [
            example(partition, index, kind, variant, target)
            for kind in ("add", "multiply")
            for variant in (0, 1)
            for target in ("solution", "strategy")
        ]
        (root / f"{partition}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path
