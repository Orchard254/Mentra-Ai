"""Save full expected/got outputs from the accepted student on every exam.

Error patterns in real model output are used to choose and design next lessons.
Usage: python scripts/output_diagnosis.py
Output: output/diagnostics/latest.json
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import accepted
from mentra.inference.language import sample

from consolidate_lessons import read_jsonl
from greetings_lesson import NAMES_DEV, greeting_rows
from semantic_roles import TRAIN_NOUNS, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from transformations import transform_rows
from word_classes import word_class_rows

LEDGER = Path("output/academy/ledger")
OUT = Path("output/diagnostics/latest.json")


def prompt_for(row: dict) -> tuple[str, str]:
    lines = row["text"].splitlines()
    prefix = row.get("answer_prefix", "Student: ")
    if prefix:
        return "\n".join(lines[:-1]) + "\n" + prefix, lines[-1].split(":", 1)[1].strip()
    return "\n".join(lines[:-1]) + "\n", lines[-1].strip()


def main() -> None:
    accepted_record = accepted(LEDGER)
    state = load(accepted_record["checkpoint"])
    model = restore_model(state)
    tokenizer = tokenizer_from_state(state)

    rng = random.Random(42)
    all_pairs = [(a, b) for a in TRAIN_NOUNS for b in TRAIN_NOUNS if a != b]
    rng.shuffle(all_pairs)
    dev_pairs = all_pairs[800:840]

    exams = {
        "greetings": greeting_rows(NAMES_DEV, "development"),
        "roles": role_rows(dev_pairs, "development", agent_only=True),
        "word_classes": word_class_rows(dev_pairs[:20], "development"),
        "transformations": transform_rows(dev_pairs, "development"),
        "cue_free": cue_free_variant([r for rows in
                                      (read_jsonl(path) for path in PRIOR_EXAMS.values()) for r in rows],
                                     "development"),
        **{name: read_jsonl(path) for name, path in PRIOR_EXAMS.items()},
    }

    report = {"accepted_lesson": accepted_record["lesson_id"],
              "weights": state["weights_sha256"], "exams": {}}
    for name, rows in exams.items():
        misses, total = [], 0
        by_family = Counter()
        miss_family = Counter()
        for row in rows:
            prompt, expected = prompt_for(row)
            out = sample(model, tokenizer, prompt, max_new_tokens=80, greedy=True)
            got = out["continuation"].strip()
            hit = got == expected
            total += int(hit)
            family = row.get("template_family", "?")
            by_family[family] += 1
            if not hit:
                miss_family[family] += 1
                if len(misses) < 40:
                    misses.append({"prompt": prompt, "expected": expected, "got": got})
        report["exams"][name] = {
            "n": len(rows), "hits": total, "accuracy": round(total / len(rows), 4),
            "misses_by_family": dict(miss_family),
            "family_sizes": dict(by_family),
            "examples": misses,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"n": e["n"], "accuracy": e["accuracy"],
                             "misses_by_family": e["misses_by_family"]}
                      for name, e in report["exams"].items()}, indent=2))


if __name__ == "__main__":
    main()
