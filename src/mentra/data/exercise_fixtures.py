"""Tiny deterministic engineering fixtures, never official educational evidence."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.language import atomic_json
from .lessons import PARTITIONS, SCHEMA

PROVENANCE = {"source": "Mentra original synthetic engineering fixture", "license": "CC0-1.0",
              "verified": True, "authorized": True}


def fixture_manifest(skill: str, *, prerequisite: str | None = None, fail: bool = False) -> dict:
    return {"schema": SCHEMA, "id": f"engineering/{skill}", "version": 1, "title": f"Engineering {skill}",
        "stage": "foundational-symbols", "grade": "engineering", "subject": "symbols", "language": "en",
        "skill": skill, "objectives": [f"Exercise native {skill} pipeline"],
        "prerequisites": [prerequisite] if prerequisite else [], "concept": "Preserve written symbol order.",
        "modality": "text", "input_format": "text instruction", "answer_format": "exact text then EOS",
        "data": {p: f"{p}.jsonl" for p in PARTITIONS},
        "training": {"steps": 2, "batch_size": 1, "gradient_accumulation": 2,
                     "learning_rate": .001, "clip_norm": 1., "optimizer_policy": "reset", "max_seconds": 120.},
        "hint_policy": {"max_level": 5, "attempts_per_level": 1, "max_attempts": 7, "diagnostic_feedback": False},
        "replay": {"fraction": .15}, "evaluation": {"max_new_tokens": 4},
        # Zero gates explicitly exercise engineering transitions, NEVER mastery.
        "graduation": {"transfer": 1. if fail else 0., "examination": 1. if fail else 0.,
                       "retention": 1. if fail else 0., "max_retention_drop": 0. if fail else 1.,
                       "per_family": {}}, "provenance": PROVENANCE, "engineering_only": True}


def write_fixtures(root: str | Path) -> tuple[Path, Path, Path]:
    root = Path(root)
    manifests = []
    for skill, prerequisite, fail in (("copy", None, False), ("join", "copy", False), ("failure", "join", True)):
        directory = root / skill
        directory.mkdir(parents=True, exist_ok=False)
        manifest = fixture_manifest(skill, prerequisite=prerequisite, fail=fail)
        for index, partition in enumerate(PARTITIONS):
            records = []
            for n in range(2):
                # Different operands, templates, source and generation groups per split.
                left, right = chr(97 + index * 2 + n), chr(107 + index * 2 + n)
                answer = left + right
                problem = (f"Copy {answer}" if skill == "copy" else f"Join {left} then {right}")
                problem = f"{index + 1}. {problem}" if partition != "train" else problem
                if fail:
                    problem = f"Impossible fixture {index}-{n}: write 40 x symbols"
                    answer = "x" * 40  # Four-token generation budget cannot succeed.
                group = f"{skill}/{partition}"
                records.append({"id": f"{group}/{n}", "skill": skill, "problem": problem, "answer": answer,
                    "evaluator": "exact", "explanation": "Write symbols in their original order.",
                    "hints": [{"level": 1, "text": "Attend to the symbols."},
                              {"level": 2, "text": "Left comes before right."},
                              {"level": 3, "text": "Preserve the written order."},
                              {"level": 4, "text": "Follow the verified worked example."},
                              {"level": 5, "text": "Now practice, then remove help."}],
                    "worked_steps": [f"Read {left}.", f"Next read {right}.", f"Write {answer}."],
                    "illustration": f"[{left}] -> [{right}]", "difficulty": 1, "family": skill,
                    "template": group, "generation_group": group, "source_group": group,
                    "language": "en", "subject": "symbols", "provenance": PROVENANCE})
            (directory / f"{partition}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        path = directory / "manifest.json"
        atomic_json(manifest, path); manifests.append(path)
    return tuple(manifests)
