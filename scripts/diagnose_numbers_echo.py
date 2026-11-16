"""Read-only diagnostic on the already-trained numbers-echo checkpoints.

No training is run. It separates free generation, response-component accuracy,
exact-response accuracy and candidate likelihood ranking using the corrected
probe format with plausible distractors.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from mentra.artifacts.language import load, restore_model
from mentra.data.documents import load_documents, select
from mentra.evaluation.academy import evaluate_probes, load_adaptive_probes
from mentra.tokenization.bpe import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "numbers" / "echo_v0.1.0"
RUN = ROOT / "runs" / "numbers-echo-experiment"


def _score(checkpoint: Path, records, tokenizer, transfer, retention, manifest):
    state = load(checkpoint)
    model = restore_model(state)
    result = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "weights_sha256": state["weights_sha256"],
        "parent_sha256": state["parent"]["sha256"] if state["parent"] else None,
    }
    for name, probes in (("transfer", transfer), ("retention", retention)):
        report = evaluate_probes(model, tokenizer, probes, manifest[f"{name}_sha256"],
                                 max_new_tokens=12)
        result[name] = {
            "first_answer_accuracy": report["first_answer_accuracy"],
            "full_response_exact_accuracy": report["full_response_exact_accuracy"],
            "choice_accuracy": report["choice_accuracy"],
            "mean_correct_answer_logp_margin": report["mean_correct_answer_logp_margin"],
            "samples": [
                {"answer": row["answer"], "continuation": row["output"]["continuation"].strip(),
                 "extracted": row["first_answer"], "margin": round(row["correct_answer_logp_margin"], 3)}
                for row in report["items"][:3]
            ],
        }
    return result


def main() -> None:
    torch.set_num_threads(1)
    records = load_documents(DATASET / "documents.jsonl")
    tokenizer = ByteBPE.fit(select(records, "train"), vocab_size=270)
    manifest = json.loads((DATASET / "MANIFEST.json").read_text(encoding="utf-8"))
    transfer = load_adaptive_probes(
        DATASET / "probes" / "transfer.jsonl", manifest["transfer_sha256"], records, tokenizer,
        probe_type="transfer", concept_ids=("numbers-sequence",),
    )
    retention = load_adaptive_probes(
        DATASET / "probes" / "retention.jsonl", manifest["retention_sha256"], records, tokenizer,
        probe_type="retention", concept_ids=("numbers-base",),
    )
    report = json.loads((RUN / "candidates" / "continuation-report.json").read_text(encoding="utf-8"))
    diagnostic = {
        "schema": "mentra-numbers-echo-diagnostic-v1",
        "scope": "read-only; no training, constrained decoding or promotion",
        "continuation_decision": report["decision"]["status"],
        "continuation_reasons": report["decision"]["reasons"],
        "development_loss_before": report["retention_before"]["letters"]["loss"],
        "development_loss_after": report["retention_after"]["letters"]["loss"],
        "parent": _score(RUN / "root" / "step-00000600.pt", records, tokenizer,
                         transfer, retention, manifest),
        "candidate": _score(RUN / "candidates" / "step-00000600.pt", records, tokenizer,
                            transfer, retention, manifest),
    }
    out = RUN / "diagnostic-report.json"
    out.write_text(json.dumps(diagnostic, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(diagnostic, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
