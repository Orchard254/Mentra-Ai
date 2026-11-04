"""Post-hoc diagnostic audit for Mentra's known weak generalization.

This is NOT a model-selection benchmark. No weight updates are performed.
Before a model can be promoted, use a separate previously untouched test.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .compare_curricula import load_student
from .qa_data import examples
from .teach import greedy_answer
from .tokenizer import ByteTokenizer


@dataclass(frozen=True)
class AuditCase:
    group: str
    skill: str
    sentence: str
    prompt: str
    expected: str


def _cases(group: str, pairs: list[tuple[str, str]], *, prefix: str = "") -> list[AuditCase]:
    rows = []
    for actor, action in pairs:
        sentence = f"{prefix}{actor.lower() if prefix else actor} {action}."
        for skill, question, answer in (("who", "Who?", actor), ("action", "Action?", action)):
            rows.append(AuditCase(group, skill, sentence, f"{sentence}\n{question} ", answer))
    return rows


def cases(seed: int = 1327) -> list[AuditCase]:
    split = examples(seed)["test"]
    original = [AuditCase("held_out_template", e.skill, e.sentence, e.prompt, e.answer)
                for skill in ("who", "action") for e in split[skill]]
    actors = ("The pilot", "The chef", "The engineer", "The sailor")
    known_actions = ("reads the book", "carries the basket", "opens the window")
    novel_actors = _cases("unseen_actors", [(a, v) for a in actors for v in known_actions])
    known_actors = ("The farmer", "The teacher", "The baker", "The nurse")
    actions = ("repairs the bike", "paints the fence", "fixes the lamp")
    novel_actions = _cases("unseen_actions", [(a, v) for a in known_actors for v in actions])
    syntax_shift = _cases("changed_sentence_structure", [(a, v) for a in known_actors
                          for v in known_actions], prefix="At dawn, ")
    result = original + novel_actors + novel_actions + syntax_shift
    assert len(result) == 96
    assert len({(c.group, c.skill, c.sentence, c.prompt) for c in result}) == len(result)
    return result


def evaluate(checkpoint: str, suite: list[AuditCase]) -> dict:
    model = load_student(checkpoint, "cpu")
    tokenizer = ByteTokenizer()
    grouped: dict[str, dict[str, dict]] = {}
    for c in suite:
        group = grouped.setdefault(c.group, {})
        cell = group.setdefault(c.skill, {"correct": 0, "eligible": 0, "excluded_by_context": 0})
        if len((c.prompt + c.expected + "\n").encode("utf-8")) - 1 > model.cfg.context_size:
            cell["excluded_by_context"] += 1
            continue
        answer = greedy_answer(model, c.prompt, tokenizer)
        cell["eligible"] += 1
        cell["correct"] += int(answer == c.expected)
    for skill_results in grouped.values():
        for v in skill_results.values():
            v["accuracy"] = round(v["correct"] / v["eligible"], 4) if v["eligible"] else None
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", default="checkpoints/mentra-v0.3.pt")
    parser.add_argument("--fixed", default="checkpoints/mentra-v0.4b-fixed.pt")
    parser.add_argument("--adaptive", default="checkpoints/mentra-v0.4b-adaptive.pt")
    parser.add_argument("--output", default="reports/robustness_v0.4c.json")
    parser.add_argument("--dataset-seed", type=int, default=1327)
    args = parser.parse_args()
    from torch import set_num_threads
    set_num_threads(2)
    suite = cases(args.dataset_seed)
    results = {name: evaluate(path, suite) for name, path in
               (("official_v0.3", args.official), ("fixed_v0.4b", args.fixed),
                ("adaptive_v0.4b", args.adaptive))}
    report = {"protocol": "Mentra V0.4c diagnostic lexical/syntactic stress audit",
              "training_updates": 0, "case_count": len(suite),
              "models": results,
              "limitations": ["This is a post-hoc audit, not a fresh promotion benchmark.",
                              "Cases reuse training grammar and some source components.",
                              "Context exclusions vary by skill and group.",
                              "Only one checkpoint per strategy and small deterministic examples."]}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
