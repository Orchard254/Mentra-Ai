"""Run the disposable V2 numbers-echo learning experiment.

Trains a fresh smoke-profile root on base digit echoes, continues one new lesson
on three-digit sequences from those exact weights, and scores raw neural outputs
on hash-pinned sealed transfer/retention catalogs. Nothing here promotes a
checkpoint or makes a curriculum-mastery claim.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load, restore_model
from mentra.curriculum.planner import accepted, register_root
from mentra.data.documents import load_documents, select
from mentra.evaluation.academy import evaluate_probes, load_adaptive_probes
from mentra.tokenization.bpe import ByteBPE
from mentra.training.continuation import continue_lesson
from mentra.training.language import LanguageOptions, train

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "numbers" / "echo_v0.1.0"
OUTPUT = ROOT / "runs" / "numbers-echo-experiment"


def _summary(report: dict) -> dict:
    return {
        "count": report["count"],
        "first_answer_accuracy": report["first_answer_accuracy"],
        "full_response_exact_accuracy": report["full_response_exact_accuracy"],
        "choice_accuracy": report["choice_accuracy"],
        "exact_items": [
            {"prompt": row["prompt"], "continuation": row["output"]["continuation"].strip(),
             "exact": row["full_response_exact"]}
            for row in report["items"]
        ],
    }


def main() -> None:
    torch.set_num_threads(1)
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)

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

    root_report = train(
        records, tokenizer, OUTPUT / "root",
        LanguageOptions(profile="smoke", stages=("letters",), sequence_length=128,
                        total_steps=600, eval_every=100, batch_size=1, seed=42,
                        lesson_id="V2/numbers-echo/root"),
    )
    register_root(root_report["checkpoint"], OUTPUT / "ledger")
    parent = accepted(OUTPUT / "ledger")
    parent_model = restore_model(load(parent["checkpoint"], expected_sha256=parent["checkpoint_sha256"]))

    continuation = continue_lesson(
        records, tokenizer, OUTPUT / "candidates",
        LanguageOptions(profile="smoke", stages=("sentences",), sequence_length=128,
                        total_steps=600, eval_every=100, batch_size=1, seed=42,
                        lesson_id="V2/numbers-echo/sequences",
                        training_ids=tuple(d["id"] for d in records
                                           if d["stage"] == "sentences" and d["split"] == "train")),
        OUTPUT / "ledger",
    )
    candidate_state = load(continuation["checkpoint"])
    candidate_model = restore_model(candidate_state)

    report = {
        "schema": "mentra-numbers-echo-experiment-v1",
        "scope": "disposable smoke-profile CPU experiment; no acceptance or learning claim",
        "tokenizer_sha256": tokenizer.sha256,
        "root_checkpoint_sha256": parent["checkpoint_sha256"],
        "root_weights_sha256": parent["weights_sha256"],
        "root_loss": {
            "first": root_report["loss_history"][0]["train"]["loss"],
            "last": root_report["loss_history"][-1]["train"]["loss"],
        },
        "candidate_checkpoint_sha256": file_sha256(continuation["checkpoint"]),
        "candidate_weights_sha256": candidate_state["weights_sha256"],
        "candidate_descends_from_root": candidate_state["parent"]["sha256"] == parent["checkpoint_sha256"],
        "continuation_decision": continuation["decision"]["status"],
        "continuation_reasons": continuation["decision"]["reasons"],
        "parent_transfer": _summary(evaluate_probes(parent_model, tokenizer, transfer,
                                                    manifest["transfer_sha256"], max_new_tokens=12)),
        "candidate_transfer": _summary(evaluate_probes(candidate_model, tokenizer, transfer,
                                                       manifest["transfer_sha256"], max_new_tokens=12)),
        "parent_retention": _summary(evaluate_probes(parent_model, tokenizer, retention,
                                                     manifest["retention_sha256"], max_new_tokens=12)),
        "candidate_retention": _summary(evaluate_probes(candidate_model, tokenizer, retention,
                                                        manifest["retention_sha256"], max_new_tokens=12)),
    }
    (OUTPUT / "experiment-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        key: report[key] for key in (
            "root_loss", "continuation_decision", "continuation_reasons",
            "parent_transfer", "candidate_transfer", "parent_retention", "candidate_retention",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
