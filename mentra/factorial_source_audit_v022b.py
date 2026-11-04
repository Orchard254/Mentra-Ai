"""Source-only V0.22b factorial audit; exploratory baseline, never training.

Run from a restored V0.10 archive checkout with a separately recovered
BENCHMARK_V0.22b_REPAIRED_PROTOCOL.json:

    python -m mentra.factorial_source_audit_v022b \
      --protocol BENCHMARK_V0.22b_REPAIRED_PROTOCOL.json \
      --source checkpoints/seed1012/mentra-v0.10-contrastive.pt \
      --output benchmarks/v0.22b_source_only.json

This is not the unrecovered V0.22b training executable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .order_curriculum import NEW_SKILLS, QUESTIONS, evaluate
from .qa_data import QAExample
from .tokenizer import ByteTokenizer


def sha_json(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def audit(protocol_path: Path, source_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    p = json.loads(protocol_path.read_text(encoding="utf-8"))
    frozen = {k: v for k, v in p.items() if k != "protocol_sha256"}
    if sha_json(frozen) != p["protocol_sha256"]:
        raise ValueError("Repaired protocol self-hash mismatch")
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != p["source_sha256"]:
        raise ValueError("Source checkpoint hash mismatch")
    if len(p["factorial_conditions"]) != 8:
        raise ValueError("Expect exactly eight factorial conditions")
    torch.set_num_threads(2)
    model = load_model(str(source_path), "cpu")
    model.eval()
    token = ByteTokenizer()
    specs = {
        **p["factorial_conditions"],
        **{
            "positive_" + str(i): form
            for i, form in enumerate(p["positive_training_controls"])
        },
    }
    rows = {}
    for name, fmt in specs.items():
        for role in ("a1", "a2", "b1", "b2"):
            if fmt.count("{" + role + "}") != 1:
                raise ValueError("Malformed semantic role in " + name)
        examples = {role: [] for role in NEW_SKILLS}
        for a1, a2, b1, b2 in p["source_semantic_pairs"]:
            for values in ((a1, a2, b1, b2), (a2, a1, b2, b1)):
                sentence = fmt.format(
                    a1=values[0], a2=values[1],
                    b1=values[2], b2=values[3],
                )
                for skill, answer in zip(NEW_SKILLS, values):
                    item = QAExample(
                        sentence + "\n" + QUESTIONS[skill],
                        answer, skill, sentence,
                    )
                    if len((item.prompt + item.answer + "\n").encode()) > 65:
                        raise ValueError("Question exceeds model context")
                    examples[skill].append(item)
        rows[name] = evaluate(model, examples, token)
    report = {
        "kind": "archived_source_step0_only",
        "protocol_sha256": p["protocol_sha256"],
        "source_sha256": p["source_sha256"],
        "training_performed": False,
        "independent_final_scored": False,
        "no_promotion": True,
        "format_scores": rows,
        "limitations": (
            "Previously trained semantic pairs; exposed V0.21 validation "
            "format endpoints; no format-transfer or optimization claim."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.protocol, args.source, args.output)
    for name, result in report["format_scores"].items():
        print(name, result["complete_sentences"])


if __name__ == "__main__":
    main()
