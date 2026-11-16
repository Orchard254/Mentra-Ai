"""Author the disposable V2 numbers-echo experiment dataset and probe catalogs.

Run from the repository root. This script writes data only; it never trains,
accepts a checkpoint or modifies an acceptance ledger.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "numbers" / "echo_v0.1.0"


def _doc(identity, stage, split, family, lines, concept_id):
    text = "\n".join(lines) + "\n"
    return {
        "id": identity,
        "title": identity.replace("-", " ").title(),
        "text": text,
        "license": "CC0-1.0",
        "approved": True,
        "provenance": "Original project-authored numbers-echo teaching prose for Mentra V2; CC0 dedication by the coding agent, 2026-11-16. No external source or private facts.",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en",
        "stage": stage,
        "family": family,
        "template_family": family + "-template",
        "version": "0.1.0",
        "storage_location": f"datasets/numbers/echo_v0.1.0/documents.jsonl#{identity}",
        "split": split,
        "concept_id": concept_id,
    }


def _training_doc(identity, stage, split, family, concept_id, examples, questions):
    lines = [
        "Lesson: Echo numbers",
        "Explanation: Say the numbers in the same order.",
    ]
    for prompt, answer in questions:
        lines.append(f"Question: Repeat after me: {prompt}")
        lines.append(f"Worked answer: {answer}")
    return _doc(identity, stage, split, family, lines, concept_id)


def _development_doc(identity, stage, family, concept_id, explanation):
    return _doc(identity, stage, "development", family, [
        "Lesson: Heldout number reading",
        "Explanation: " + explanation,
    ], concept_id)


def _sequences(length, count):
    digits = "123456789"
    result = []
    for first in digits:
        for second in digits:
            if length == 2:
                result.append(f"{first} {second}")
            else:
                for third in digits:
                    result.append(f"{first} {second} {third}")
    return result[:count]


def build_documents():
    two_digit = _sequences(2, 81)
    base_train = [str(digit) for digit in range(1, 10)] + two_digit[:51]
    retention = two_digit[-10:]
    base = []
    for index in range(len(base_train) // 4):
        chunk = base_train[index * 4:(index + 1) * 4]
        base.append(_training_doc(
            f"ne-base-tr-{index + 1:02d}", "letters", "train",
            f"ne-base-tr-{index + 1:02d}", "numbers-base",
            chunk, [(value, value) for value in chunk],
        ))
    base.append(_development_doc(
        "ne-base-dev-01", "letters", "ne-base-dev-01", "numbers-base",
        "Read printed numbers carefully before repeating them.",
    ))
    base.append(_development_doc(
        "ne-base-dev-02", "letters", "ne-base-dev-02", "numbers-base",
        "A heldout page of numbers for measuring retention, not teaching.",
    ))

    three_digit = _sequences(3, 90)
    seq_train = three_digit[:80]
    transfer = three_digit[80:90]
    sequence = []
    for index in range(len(seq_train) // 4):
        chunk = seq_train[index * 4:(index + 1) * 4]
        sequence.append(_training_doc(
            f"ne-seq-tr-{index + 1:02d}", "sentences", "train",
            f"ne-seq-tr-{index + 1:02d}", "numbers-sequence",
            chunk, [(value, value) for value in chunk],
        ))
    sequence.append(_development_doc(
        "ne-seq-dev-01", "sentences", "ne-seq-dev-01", "numbers-sequence",
        "Longer number sequences held out from teaching, used only for development measurement.",
    ))
    return base + sequence, retention, transfer


def _distractors(answer):
    """Three plausible wrong echoes that differ from the answer in one digit."""
    parts = answer.split()
    result = []
    for position in range(len(parts)):
        for digit in "123456789":
            if digit == parts[position]:
                continue
            candidate = list(parts)
            candidate[position] = digit
            value = " ".join(candidate)
            if value != answer and value not in result:
                result.append(value)
                if len(result) == 3:
                    return result
    raise ValueError(f"not enough distractors for {answer}")


def _probe_rows(probe_type, concept_id, answers, family):
    rows = []
    for index, answer in enumerate(answers, 1):
        rows.append({
            "id": f"ne-{probe_type}-{index:02d}",
            "prompt": f"Question: Repeat after me: {answer}\nWorked answer:",
            "answer": answer,
            "choices": [answer, *_distractors(answer)],
            "split": "examination",
            "probe_type": probe_type,
            "concept_id": concept_id,
            "category": "exact_echo",
            "family": family,
            "template_family": family + "-template",
        })
    return rows


def build_probes(retention_answers, transfer_answers):
    transfer = _probe_rows(
        "transfer", "numbers-sequence", transfer_answers, "ne-sealed-transfer-family",
    )
    retention = _probe_rows(
        "retention", "numbers-base", retention_answers, "ne-sealed-retention-family",
    )
    return transfer, retention


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    documents, retention_answers, transfer_answers = build_documents()
    documents_sha = _write_jsonl(DATASET / "documents.jsonl", documents)
    transfer, retention = build_probes(retention_answers, transfer_answers)
    transfer_sha = _write_jsonl(DATASET / "probes" / "transfer.jsonl", transfer)
    retention_sha = _write_jsonl(DATASET / "probes" / "retention.jsonl", retention)

    config = {
        "schema": "mentra-adaptive-lesson-v1",
        "student_id": "v2-numbers-echo-experiment",
        "ledger": "runs/numbers-echo-experiment/ledger",
        "corpus": "datasets/numbers/echo_v0.1.0/documents.jsonl",
        "output": "runs/numbers-echo-experiment/candidates",
        "session_log": "runs/numbers-echo-experiment/sessions.jsonl",
        "active_concept_id": "numbers-sequence",
        "objectives": [
            {
                "concept_id": "numbers-base",
                "learning_goal": "Repeat single digits and two-digit sequences exactly in order",
                "prerequisite_status": "TRANSFER_VERIFIED",
                "mastery_status": "RETENTION_VERIFIED",
                "mastery_criteria": ["exact echo of unseen ordering", "retention of base mapping"],
            },
            {
                "concept_id": "numbers-sequence",
                "learning_goal": "Repeat three-digit number sequences exactly in order",
                "prerequisites": ["numbers-base"],
                "prerequisite_status": "TRANSFER_VERIFIED",
                "mastery_status": "RETENTION_VERIFIED",
                "mastery_criteria": ["exact echo of unseen three-digit orderings", "retention of numbers-base"],
            },
        ],
        "learner": [
            {
                "concept_id": "numbers-base",
                "status": "RETENTION_VERIFIED",
                "attempts": 6, "independent_attempts": 4, "transfer_passes": 2, "retention_passes": 2,
            },
            {"concept_id": "numbers-sequence", "status": "UNKNOWN"},
        ],
        "identities_by_concept": {
            "numbers-base": [d["id"] for d in documents if d["stage"] == "letters" and d["split"] == "train"],
            "numbers-sequence": [d["id"] for d in documents if d["stage"] == "sentences" and d["split"] == "train"],
        },
        "stage_by_concept": {"numbers-base": "letters", "numbers-sequence": "sentences"},
        "probes": {
            "transfer": [{
                "concept_id": "numbers-sequence",
                "path": "datasets/numbers/echo_v0.1.0/probes/transfer.jsonl",
                "sha256": transfer_sha,
                "minimum_accuracy": 0.75,
                "minimum_items_per_category": 3,
            }],
            "retention": [{
                "concept_id": "numbers-base",
                "path": "datasets/numbers/echo_v0.1.0/probes/retention.jsonl",
                "sha256": retention_sha,
                "minimum_accuracy": 0.75,
                "minimum_items_per_category": 3,
            }],
        },
        "training": {
            "total_steps": 600, "sequence_length": 128, "eval_every": 100,
            "lesson_id": "V2/numbers-echo/sequences", "max_runtime_seconds": 900.0,
        },
        "min_targets_per_update": 3,
        "max_turns": 16,
        "seed": 42,
        "max_new_tokens": 12,
        "scope": "disposable learning experiment; not an accepted student or K0/F1 certification",
    }
    (DATASET / "lesson_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (DATASET / "MANIFEST.json").write_text(json.dumps({
        "schema": "mentra-numbers-echo-dataset-v1",
        "documents_sha256": documents_sha,
        "transfer_sha256": transfer_sha,
        "retention_sha256": retention_sha,
        "status": "disposable_experiment_only",
        "license": "CC0-1.0",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "documents": len(documents),
        "transfer_probes": len(transfer),
        "retention_probes": len(retention),
        "documents_sha256": documents_sha,
        "transfer_sha256": transfer_sha,
        "retention_sha256": retention_sha,
        "path": str(DATASET.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
