"""V0.31 read-only audit: distinguish observable task skills from reusable patterns.

No training, checkpoint selection, final-test access, or model promotion.
All probed validation questions are EXPOSED DIAGNOSTICS after the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .copy_curriculum import make_splits, score_copy
from .order_curriculum import NEW_SKILLS, build_dataset
from .qa_data import examples as qa_examples
from .syntax_curriculum import batched_answers
from .tokenizer import ByteTokenizer

VERSION = "mentra-v0.31-read-only-pattern-inventory-v1"
CHECKPOINTS = {
    "official_v0.3": ("checkpoints/mentra-v0.3.pt", "a9c834e4b8a7bbb593f51e086eb860b8f9dba5e5caa819732c05f0786062438f"),
    "research_v0.10_seed1012": ("checkpoints/seed1012/mentra-v0.10-contrastive.pt", "fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18"),
}
PREFIXES = {"familiar": "", "now_prefix": "Now ", "at_dawn_prefix": "At dawn "}
ORDER_INDICES = tuple(range(1, 96, 3))  # Distinct from V0.30 expanded indices.
COPY_INDICES = tuple(range(12, 36))  # Distinct from the first-12 V0.28b sentinel.
QA_SEED, ORDER_SEED, COPY_SEED = 1327, 910, 202605


def sha_bytes(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_json(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cases():
    original = qa_examples(QA_SEED)["val"]
    qa = {
        variant: {role: [(prefix + item.prompt, item.answer) for item in original[role]]
                  for role in ("who", "action")}
        for variant, prefix in PREFIXES.items()
    }
    old_order, _ = build_dataset(ORDER_SEED)
    ordering = {role: [(old_order["val"][role][i].prompt, old_order["val"][role][i].answer)
                       for i in ORDER_INDICES] for role in NEW_SKILLS}
    copies = make_splits(COPY_SEED)["val"]
    copying = [copies[i] for i in COPY_INDICES]
    for group in qa.values():
        for rows in group.values():
            if len(rows) != 12 or max(len((p + ans + "\n").encode()) for p, ans in rows) > 65:
                raise ValueError("QA slice or 64-token context mismatch")
    if set(ORDER_INDICES) & set(range(0, 96, 3)):
        raise ValueError("V0.30 expanded evaluation overlap")
    if set(COPY_INDICES) & set(range(12)):
        raise ValueError("V0.28b copied example overlap")
    if any(len(items) != 32 for items in ordering.values()) or len(copying) != 24:
        raise ValueError("Incorrect sample counts")
    return qa, ordering, copying


def protocol():
    qa, ordering, copying = cases()
    spec = {
        "version": VERSION,
        "code_sha256": sha_bytes(__file__),
        "checkpoints": {name: {"path": path, "sha256": digest}
                        for name, (path, digest) in CHECKPOINTS.items()},
        "qa_dataset": "Existing V0.3 validation subset; never fresh independent testing",
        "qa_seed": QA_SEED,
        "qa_variants": PREFIXES,
        "qa_items_per_role_per_variant": 12,
        "two_event_source": "Historical V0.9 validation; already related to earlier research",
        "two_event_roles": list(NEW_SKILLS),
        "order_indices": list(ORDER_INDICES),
        "copy_indices": list(COPY_INDICES),
        "case_hashes": {
            "qa": sha_json(qa),
            "two_event": sha_json(ordering),
            "copy": sha_json([(e.prompt, e.answer) for e in copying]),
        },
        "interpretation": "Read-only capabilities audit. Passing a familiar QA test shows observed behavior, not discovery of an invariant pattern. No mastered declaration without separate independently sealed generalization and retention.",
        "no_training": True,
        "no_final_test": True,
        "no_model_weights_saved": True,
        "no_promotion": True,
        "cpu_threads": 2,
    }
    spec["protocol_sha256"] = sha_json(spec)
    return spec


def verify(frozen):
    if frozen != protocol():
        raise ValueError("Frozen code, examples, or protocol changed")
    if frozen["protocol_sha256"] != sha_json({k: v for k, v in frozen.items() if k != "protocol_sha256"}):
        raise ValueError("Bad protocol self-hash")
    for p, expected in CHECKPOINTS.values():
        if sha_bytes(p) != expected:
            raise ValueError("Unexpected checkpoint bytes: " + p)


def score_examples(model, tokenizer, examples):
    guesses = batched_answers(model, [x[0] for x in examples], tokenizer, limit=29, batch_size=32)
    correct = sum(pred == expected for pred, (_, expected) in zip(guesses, examples))
    return {"correct": correct, "total": len(examples)}


def assess(frozen: dict, output: Path):
    if output.exists():
        raise FileExistsError(output)
    verify(frozen)
    torch.set_num_threads(2)
    tokenizer = ByteTokenizer()
    qa, ordering, copying = cases()
    result = {}
    for name, (p, _) in CHECKPOINTS.items():
        model = load_model(p, "cpu")
        row = {
            "checkpoint": name,
            "qa": {variant: {role: score_examples(model, tokenizer, data)
                             for role, data in group.items()}
                   for variant, group in qa.items()},
            "two_event": {role: score_examples(model, tokenizer, items)
                          for role, items in ordering.items()},
            "copy": {k: v for k, v in score_copy(model, copying, tokenizer).items()
                     if k in ("exact", "total", "accuracy", "aligned_char_accuracy")},
        }
        result[name] = row
        print(name, "qa familiar", row["qa"]["familiar"], "two-event", row["two_event"], flush=True)
    payload = {
        "version": VERSION,
        "protocol_sha256": frozen["protocol_sha256"],
        "results": result,
        "patterns_are_not_skills": True,
        "final_examined": False,
        "training_performed": False,
        "no_weights_saved": True,
        "no_promotion": True,
        "warning": "Every case scored here is now an exposed diagnostic. No learning or mastery inferred from scores alone.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/v0.31_pattern_inventory.json"))
    args = parser.parse_args()
    if args.freeze:
        if args.freeze.exists():
            raise FileExistsError(args.freeze)
        args.freeze.write_text(json.dumps(protocol(), indent=2) + "\n", encoding="utf-8")
    else:
        assess(json.loads(args.protocol.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
