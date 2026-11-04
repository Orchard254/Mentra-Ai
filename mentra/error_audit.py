"""V0.11c: post-hoc error taxonomy on the already-exposed V0.11b audit.

Never trains or selects a model. Reproduces all four output predictions per
sentence, checks their exact counts against the published V0.11b audit, then
classifies wrong outputs by whether they point to the other event, confuse
actor/action types, or fail to name either input span.

These benchmarks are EXPOSED: do not use them to tune V0.12 checkpoints.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .order_curriculum import NEW_SKILLS
from .structure_benchmark import (SEEDS, FAMILIES, build_cases,
                                  fresh_lexicons_11, verify_protocol)
from .syntax_curriculum import batched_answers
from .tokenizer import ByteTokenizer
from .workflow import digest

CATEGORIES = ("exact", "other_event_same_role_type", "wrong_role_type",
              "empty", "other_text")


def classify_answer(skill: str, predicted: str, expected: dict[str, str]) -> str:
    """Give mutually exclusive error classes for one four-label sentence."""
    if skill not in NEW_SKILLS or set(expected) != set(NEW_SKILLS):
        raise ValueError("Expected all four question labels")
    if predicted == expected[skill]:
        return "exact"
    same = ("first_who", "last_who") if skill.endswith("who") else (
        "first_action", "last_action")
    other = next(k for k in same if k != skill)
    if predicted == expected[other]:
        return "other_event_same_role_type"
    opposite = ("first_action", "last_action") if skill.endswith("who") else (
        "first_who", "last_who")
    if predicted in (expected[k] for k in opposite):
        return "wrong_role_type"
    if not predicted:
        return "empty"
    return "other_text"


def classify_family(model, cases: dict, tokenizer: ByteTokenizer) -> dict:
    """Score four questions per sentence, retaining per-role error counts."""
    lengths = {len(cases[k]) for k in NEW_SKILLS}
    if len(lengths) != 1:
        raise ValueError("Unequal number of cases across roles")
    n = lengths.pop()
    if n == 0:
        raise ValueError("Empty family")
    outputs = {s: batched_answers(model, [e.prompt for e in cases[s]],
                                   tokenizer, limit=9, batch_size=32)
               for s in NEW_SKILLS}
    counts = {s: Counter({k: 0 for k in CATEGORIES}) for s in NEW_SKILLS}
    complete = 0
    max_prompt_bytes = 0
    max_training_window_bytes = 0
    for i in range(n):
        sentences = {cases[s][i].sentence for s in NEW_SKILLS}
        if len(sentences) != 1:
            raise ValueError("Mismatched sentences across roles")
        expected = {s: cases[s][i].answer for s in NEW_SKILLS}
        if len(set(expected.values())) != 4:
            raise ValueError("This benchmark requires four distinct input spans")
        row = []
        for s in NEW_SKILLS:
            e = cases[s][i]
            max_prompt_bytes = max(max_prompt_bytes, len(e.prompt.encode("utf-8")))
            max_training_window_bytes = max(
                max_training_window_bytes, len((e.prompt + e.answer + "\n").encode("utf-8")))
            pred = outputs[s][i]
            category = classify_answer(s, pred, expected)
            counts[s][category] += 1
            row.append(category == "exact")
        complete += int(all(row))
    return {"sentences": n, "complete": complete,
            "question_total": n * len(NEW_SKILLS),
            "error_categories": {s: dict(counts[s]) for s in NEW_SKILLS},
            "max_prompt_bytes": max_prompt_bytes,
            "max_prompt_answer_newline_bytes": max_training_window_bytes}


def summarize_family_scores(families: dict) -> dict:
    total = sum(r["sentences"] for r in families.values())
    by_role = {s: {category: sum(r["error_categories"][s][category]
                                   for r in families.values())
                   for category in CATEGORIES}
               for s in NEW_SKILLS}
    return {"sentences": total,
            "complete": sum(r["complete"] for r in families.values()),
            "question_total": total * len(NEW_SKILLS),
            "roles": by_role,
            "max_prompt_bytes": max(r["max_prompt_bytes"] for r in families.values()),
            "max_prompt_answer_newline_bytes": max(
                r["max_prompt_answer_newline_bytes"] for r in families.values())}


def audit(frozen: dict, reference: dict, sources: dict, output: Path) -> dict:
    """Verify the frozen original report and weights before post-hoc diagnosis."""
    if output.exists():
        raise FileExistsError(output)
    verify_protocol(frozen)
    if reference["protocol_sha256"] != frozen["protocol_sha256"]:
        raise ValueError("Reference report does not match frozen protocol")
    torch.set_num_threads(2)
    vocab = fresh_lexicons_11(frozen["pairs_per_seed"])
    tokenizer = ByteTokenizer()
    result = {}
    for seed in SEEDS:
        if set(sources[seed]) != {"ordinary", "contrastive"}:
            raise ValueError("Both arms required")
        result[str(seed)] = {}
        for arm, path in sources[seed].items():
            if digest(Path(path)) != reference["sources"][str(seed)][arm]:
                raise ValueError(f"Checkpoint SHA mismatch: {seed}/{arm}")
            model = load_model(str(path), "cpu")
            row = {}
            for stage, reference_key in (("val", "validation"), ("test", "final_test")):
                cases = build_cases(vocab[seed][stage], seed, stage, frozen["pairs_per_seed"])
                families = {family: classify_family(model, cases[family], tokenizer)
                            for family in FAMILIES}
                summary = summarize_family_scores(families)
                original = reference["results"][str(seed)][arm][reference_key]
                aggregate = original["aggregate"]
                if summary["complete"] != aggregate["complete_sentences"]["correct"]:
                    raise ValueError("Whole-sentence count disagrees with frozen audit")
                for role in NEW_SKILLS:
                    if summary["roles"][role]["exact"] != aggregate["roles"][role]["correct"]:
                        raise ValueError(f"Exact count disagrees with frozen audit: {role}")
                for family, detail in families.items():
                    if detail["complete"] != original["families"][family]["complete_sentences"]["correct"]:
                        raise ValueError(f"Family count disagrees with frozen audit: {family}")
                row[reference_key] = {"families": families, "summary": summary}
            result[str(seed)][arm] = row
            if digest(Path(path)) != reference["sources"][str(seed)][arm]:
                raise ValueError("Checkpoint changed during audit")
    report = {
        "study": "mentra-v0.11c-posthoc-error-taxonomy",
        "status": "diagnostic only: no training, checkpoint selection, or promotion",
        "protocol_sha256": frozen["protocol_sha256"],
        "sources": reference["sources"],
        "results": result,
        "limitations": [
            "Both splits have been exposed by the earlier V0.11b report",
            "Error classes are string-match observations, not mechanistic explanations",
            "The four target spans are short synthetic strings and distinct by construction",
            "Data pairs and multiple checkpoints are correlated",
            "Never tune a new model on these examples",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", default="BENCHMARK_V0.11b_PROTOCOL.json")
    p.add_argument("--reference", default="benchmarks/v0.11b_frozen_audit.json")
    p.add_argument("--output", default="benchmarks/v0.11c_posthoc_error_audit.json")
    p.add_argument("--seed1012-ordinary", default="checkpoints/seed1012/mentra-v0.10-ordinary.pt")
    p.add_argument("--seed1012-contrastive", default="checkpoints/seed1012/mentra-v0.10-contrastive.pt")
    p.add_argument("--seed1013-ordinary", default="checkpoints/seed1013/mentra-v0.10-ordinary.pt")
    p.add_argument("--seed1013-contrastive", default="checkpoints/seed1013/mentra-v0.10-contrastive.pt")
    args = p.parse_args()
    sources = {1112: {"ordinary": args.seed1012_ordinary,
                      "contrastive": args.seed1012_contrastive},
               1113: {"ordinary": args.seed1013_ordinary,
                      "contrastive": args.seed1013_contrastive}}
    ref_path = Path(args.reference)
    report = audit(json.loads(Path(args.protocol).read_text(encoding="utf-8")),
                   json.loads(ref_path.read_text(encoding="utf-8")), sources,
                   Path(args.output))
    # Display a compact summary for the user while retaining detailed JSON.
    for seed in SEEDS:
        for arm in ("ordinary", "contrastive"):
            stage = report["results"][str(seed)][arm]["final_test"]["summary"]
            print(f"{seed} {arm} complete={stage['complete']}/{stage['sentences']}")
            print({skill: stage["roles"][skill] for skill in NEW_SKILLS})
    print("reference_sha256", digest(ref_path))


if __name__ == "__main__":
    main()
