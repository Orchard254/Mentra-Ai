"""Read-only analysis of the first SAME/DIFFERENT decision on rejected checkpoints.

Does not change weights, consume examinations, train, or write a new run.
Reads TRAIN and public VALIDATION only. Compares teacher-forced character
completion against the exact first character the student must choose alone.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.data.lessons import Lesson
from mentra.inference.student import problem_prompt


def probe_record(model, tokenizer, problem: str, expected: str) -> dict:
    """Score the actual first answer token and each subsequent teacher-forced token."""
    if expected not in {"SAME", "DIFFERENT"}:
        raise ValueError("this probe is only for SAME/DIFFERENT")
    prompt_ids = [1, *tokenizer.encode(problem_prompt(problem))]
    answer_ids = [*tokenizer.encode(expected), 2]
    if len(prompt_ids) + len(answer_ids) - 1 > model.cfg.context_size:
        raise ValueError("record exceeds frozen model context")
    device = next(model.parameters()).device
    inputs = torch.tensor([prompt_ids + answer_ids[:-1]], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(inputs)[0][0, len(prompt_ids) - 1:]
        # A first-token decision is NOT conditional on any correct answer letters.
        first_logits = logits[0].clone()
        first_logits[[0, 1, 3]] = -torch.inf
        first_logits[tokenizer.vocab_size:] = -torch.inf
        choice = int(first_logits.argmax().item())
        first_probs = F.softmax(first_logits, dim=-1)
        target = torch.tensor(answer_ids, dtype=torch.long, device=device)
        nll = F.cross_entropy(logits.float(), target, reduction="none")
        targets = tuple(int(x) for x in target.tolist())
    same_first = tokenizer.encode("SAME")[0]
    different_first = tokenizer.encode("DIFFERENT")[0]
    return {
        "expected": expected,
        "first_correct": choice == targets[0],
        "first_token": choice,
        "first_token_text": tokenizer.decode([choice], errors="replace"),
        "correct_first_probability": float(first_probs[targets[0]].item()),
        "same_first_probability": float(first_probs[same_first].item()),
        "different_first_probability": float(first_probs[different_first].item()),
        "first_nll": float(nll[0].item()),
        "suffix_nll": float(nll[1:].mean().item()),
        "suffix_accuracy": float((logits[1:].argmax(-1) == target[1:]).float().mean().item()),
        "supervised_token_count": len(targets),
    }


def grouped(rows: list[dict]) -> dict:
    """Average by true label; distinguish answer recognition from spelling."""
    results = {}
    for label in ("SAME", "DIFFERENT"):
        selected = [item for item in rows if item["expected"] == label]
        if not selected:
            raise ValueError(f"no {label} records to audit")
        mean = lambda key: round(sum(item[key] for item in selected) / len(selected), 5)
        results[label] = {
            "count": len(selected),
            "first_token_accuracy": mean("first_correct"),
            "p_correct_first": mean("correct_first_probability"),
            "p_S": mean("same_first_probability"),
            "p_D": mean("different_first_probability"),
            "first_token_nll": mean("first_nll"),
            "teacher_forced_suffix_nll": mean("suffix_nll"),
            "teacher_forced_suffix_accuracy": mean("suffix_accuracy"),
            "answer_tokens_including_eos": sorted({x["supervised_token_count"] for x in selected}),
            "predicted_first_tokens": dict(
                sorted({p: sum(x["first_token_text"] == p for x in selected)
                        for p in {x["first_token_text"] for x in selected}}.items())),
        }
    return results


def inspect_run(root: Path) -> dict:
    path = root / "runs" / "same_different" / "report.json"
    if not path.is_file():
        raise FileNotFoundError(f"rejected reasoning report missing: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["decision"]["status"] != "rejected":
        raise ValueError("use this diagnostic only on rejected candidates")
    state = load(report["candidate"]["path"],
                 expected_sha256=report["candidate"]["sha256"])
    tokenizer = tokenizer_from_state(state)
    model = restore_model(state).eval()
    lesson = Lesson.load(root / "lessons" / "same_different" / "manifest.json")
    if lesson.sha256 != report["dataset_sha256"]:
        raise ValueError("lesson no longer matches the rejected run report")
    if report["candidate"]["sha256"] == report["parent"]["sha256"]:
        raise ValueError("candidate unexpectedly identical to its safe parent")
    results = {
        "run": root.name,
        "decision": report["decision"]["status"],
        "candidate_sha256": report["candidate"]["sha256"],
        "source_lesson_sha256": lesson.sha256,
        "model": state["config"],
        "token_ids": {
            "SAME": tokenizer.encode("SAME"),
            "DIFFERENT": tokenizer.encode("DIFFERENT"),
        },
        "parts": {},
    }
    for partition in ("train", "validation"):
        split = lesson.split(partition)
        measured = [probe_record(model, tokenizer, ex.problem, ex.answer)
                    for ex in split]
        results["parts"][partition] = grouped(measured)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+",
                        default=[Path("runs/reasoning-primitives-001"),
                                 Path("runs/reasoning-primitives-002")],
                        type=Path)
    args = parser.parse_args()
    for root in args.runs:
        result = inspect_run(root.resolve())
        print("\nRUN:", result["run"])
        print("Candidate:", result["candidate_sha256"][:16])
        print("Answer token IDs:", result["token_ids"])
        for split, families in result["parts"].items():
            print("  ", split.upper(), "(no examination questions used)")
            for label, x in families.items():
                print(f"    {label} count={x['count']} "
                      f"first-token-accuracy={x['first_token_accuracy']:.1%} "
                      f"P(correct-first)={x['p_correct_first']:.3f} "
                      f"P(S)={x['p_S']:.3f} P(D)={x['p_D']:.3f} "
                      f"first-NLL={x['first_token_nll']:.3f} "
                      f"suffix-NLL={x['teacher_forced_suffix_nll']:.3f} "
                      f"suffix-accuracy={x['teacher_forced_suffix_accuracy']:.1%} "
                      f"first-predictions={x['predicted_first_tokens']}")
    print("\nRead-only diagnostic complete. No checkpoint or assessment changed.")


if __name__ == "__main__":
    main()
