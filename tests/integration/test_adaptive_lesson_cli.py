"""End-to-end adaptive lesson CLI with real native checkpoints and sealed probes."""
import hashlib
import json
from pathlib import Path

import pytest

from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted, register_root
from mentra.data.academy import AcademyCorpus
from mentra.data.documents import select
from mentra.interfaces.adaptive import build_verified_target_catalog
from mentra.interfaces.cli import parser
from mentra.interfaces.lesson_config import execute_lesson, load_lesson_config
from mentra.orchestration.sessions import read_session_records
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train
from mentra.training.teacher_updates import NativeTeacherMicroTrainer


LESSON_ID = "V2/Teacher/cli-e2e"


def _doc(identity, stage, split, family, text, concept_id=None):
    row = {
        "id": identity, "text": text, "license": "CC0-1.0",
        "provenance": "authored integration fixture", "language": "en",
        "stage": stage, "family": family, "template_family": family + "-template",
        "version": "test-v1", "storage_location": "tests", "split": split,
        "approved": True,
    }
    if concept_id:
        row["concept_id"] = concept_id
    row["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return row


def _records():
    return [
        _doc("parent-train", "letters", "train", "parent-marks",
             "Lesson: Parent marks\nExplanation:\nRecognize the first written mark.\n"
             "Examples:\nmark\nQuestion: What is the first mark?\nAnswer: mark\n", "letters"),
        _doc("parent-dev", "letters", "development", "parent-dev-marks",
             "Lesson: Parent development marks\nExplanation:\nRead a heldout written mark.\n",
             "letters"),
        _doc("lesson-train-one", "sentences", "train", "lesson-one",
             "Lesson: Combine one\nExplanation:\nCombine known marks into a written sentence.\n"
             "Examples:\nmark + mark -> mark mark\nQuestion: Combine the marks?\nAnswer: mark mark\n",
             "sentences"),
        _doc("lesson-train-two", "sentences", "train", "lesson-two",
             "Lesson: Combine two\nExplanation:\nCombine two known marks into a longer sentence.\n"
             "Examples:\nmark + mark + mark -> mark mark mark\n"
             "Question: Combine three marks?\nAnswer: mark mark mark\n", "sentences"),
        _doc("lesson-dev", "sentences", "development", "lesson-dev",
             "Lesson: Heldout combination\nExplanation:\nScore a heldout written sentence.\n",
             "sentences"),
    ]


def _probe_catalog(path, probe_type, concept_id, answer, marker):
    row = {
        "id": f"{probe_type}-sealed-1", "prompt": f"{marker}: respond with {answer}",
        "answer": answer, "choices": [answer, "not-this-answer"], "split": "examination",
        "probe_type": probe_type, "concept_id": concept_id, "category": "exact",
        "family": f"sealed-{probe_type}-family", "template_family": f"sealed-{probe_type}-template",
    }
    raw = (json.dumps(row, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _config(tmp_path, parent, child, transfer_sha, retention_sha, session_log):
    config = {
        "schema": "mentra-adaptive-lesson-v1",
        "student_id": "one-native-student",
        "ledger": str(tmp_path / "ledger"),
        "corpus": str(tmp_path / "corpus.jsonl"),
        "output": str(tmp_path / "candidates"),
        "session_log": str(session_log),
        "active_concept_id": "sentences",
        "objectives": [
            {"concept_id": "letters", "learning_goal": "Recognize written marks",
             "prerequisite_status": "TRANSFER_VERIFIED", "mastery_status": "RETENTION_VERIFIED"},
            {"concept_id": "sentences", "learning_goal": "Combine known marks",
             "prerequisites": ["letters"], "prerequisite_status": "TRANSFER_VERIFIED",
             "mastery_status": "RETENTION_VERIFIED"},
        ],
        "learner": [
            {"concept_id": "letters", "status": "TRANSFER_VERIFIED", "attempts": 2,
             "independent_attempts": 2, "transfer_passes": 2},
            {"concept_id": "sentences", "status": "RETENTION_VERIFIED", "attempts": 3,
             "guided_attempts": 1, "independent_attempts": 2,
             "transfer_passes": 1, "retention_passes": 1},
        ],
        "identities_by_concept": {"sentences": ["lesson-train-one", "lesson-train-two"]},
        "stage_by_concept": {"sentences": "sentences"},
        "probes": {
            "transfer": [{
                "concept_id": "sentences", "path": str(tmp_path / "transfer.jsonl"),
                "sha256": transfer_sha, "minimum_accuracy": 1.0,
                "minimum_items_per_category": 1,
            }],
            "retention": [{
                "concept_id": "letters", "path": str(tmp_path / "retention.jsonl"),
                "sha256": retention_sha, "minimum_accuracy": 1.0,
                "minimum_items_per_category": 1,
            }],
        },
        "training": {
            "total_steps": 1, "sequence_length": 16, "eval_every": 1,
            "lesson_id": LESSON_ID, "max_runtime_seconds": 600.0,
        },
        "min_targets_per_update": 2,
        "max_turns": 4,
        "seed": 7,
        "max_new_tokens": 8,
        "initial_checkpoint_sha256": child.child_checkpoint_sha256,
        "initial_weights_sha256": child.child_weights_sha256,
    }
    path = tmp_path / "lesson.json"
    path.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    return path


def test_adaptive_lesson_cli_scores_real_candidate_against_hash_pinned_probes(tmp_path):
    records = _records()
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8"
    )
    tokenizer = ByteBPE.fit(select(records, "train"), vocab_size=270)
    root = train(
        records, tokenizer, tmp_path / "root",
        LanguageOptions(profile="smoke", stages=("letters",), sequence_length=16,
                        total_steps=1, eval_every=1, lesson_id="V2/root"),
    )
    ledger = tmp_path / "ledger"
    register_root(root["checkpoint"], ledger)
    parent = accepted(ledger)
    assert parent["checkpoint_sha256"] == file_sha256(root["checkpoint"])

    identities = {"sentences": ("lesson-train-one", "lesson-train-two")}
    stages = {"sentences": "sentences"}
    catalog = build_verified_target_catalog(AcademyCorpus(records), identities, stages)
    assert len(catalog) == 2
    options = LanguageOptions(
        profile="smoke", stages=("sentences",), training_ids=tuple(sorted(sum(identities.values(), ()))),
        sequence_length=16, total_steps=1, eval_every=1, lesson_id=LESSON_ID,
    )
    trainer = NativeTeacherMicroTrainer(
        records, tokenizer, tmp_path / "candidates", options, ledger, catalog,
    )
    child = trainer.apply_update(
        "one-native-student", parent["checkpoint_sha256"], parent["weights_sha256"], catalog[:2],
    )
    assert child.child_checkpoint_sha256 != parent["checkpoint_sha256"]
    assert child.child_weights_sha256 != parent["weights_sha256"]

    transfer_sha = _probe_catalog(tmp_path / "transfer.jsonl", "transfer", "sentences",
                                  "sealed-answer", "ZQ7-TRANSFER")
    retention_sha = _probe_catalog(tmp_path / "retention.jsonl", "retention", "letters",
                                   "sealed-mark", "ZQ7-RETENTION")
    session_log = tmp_path / "sessions.jsonl"
    config_path = _config(tmp_path, parent, child, transfer_sha, retention_sha, session_log)
    loaded = load_lesson_config(config_path)
    assert loaded["probes"]["transfer"][0]["sha256"] == transfer_sha

    args = parser().parse_args([
        "v2", "--threads", "1", "adaptive-lesson", "--config", str(config_path),
    ])
    assert args.operation == "adaptive-lesson"
    assert args.config == config_path

    from mentra.interfaces.language import execute
    report = execute(args)
    assert report["status"] == "progression_blocked"
    assert report["trace"] == ["teacher_decision", "progression_blocked"]
    evidence = report["assessment"]
    assert evidence["checkpoint_sha256"] == child.child_checkpoint_sha256
    assert evidence["parent_checkpoint_sha256"] == parent["checkpoint_sha256"]
    assert evidence["parent_weights_sha256"] == parent["weights_sha256"]
    assert evidence["candidate_weights_sha256"] == child.child_weights_sha256
    assert evidence["transfer"]["reports"][0]["probe_sha256"] == transfer_sha
    assert evidence["transfer"]["reports"][0]["items"] == 1
    retention_report = evidence["retention"]["reports"][0]
    assert retention_report["probe_type"] == "retention"
    assert retention_report["status"] in {"measured", "not_previously_mastered"}
    assert isinstance(retention_report["regressed_ids"], list)
    assert retention_report["passed"] is not True
    assert report["session_record_sha256"] is not None

    records_on_disk = read_session_records(session_log)
    assert len(records_on_disk) == 1
    assert records_on_disk[0]["checkpoint_sha256"] == child.child_checkpoint_sha256
    assert b"sealed-answer" not in session_log.read_bytes()


def test_cli_rejects_a_tampered_probe_catalog(tmp_path):
    records = _records()
    (tmp_path / "corpus.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8"
    )
    sha = _probe_catalog(tmp_path / "transfer.jsonl", "transfer", "sentences",
                         "tampered-answer", "ZQ7-TAMPER")
    (tmp_path / "retention.jsonl").write_text("{}\n", encoding="utf-8")
    config = {
        "schema": "mentra-adaptive-lesson-v1", "student_id": "student",
        "ledger": str(tmp_path / "ledger"), "corpus": str(tmp_path / "corpus.jsonl"),
        "output": str(tmp_path / "candidates"), "active_concept_id": "sentences",
        "objectives": [], "learner": [], "identities_by_concept": {},
        "stage_by_concept": {}, "training": {},
        "probes": {
            "transfer": [{"concept_id": "sentences", "path": str(tmp_path / "transfer.jsonl"),
                          "sha256": sha, "minimum_accuracy": 1.0,
                          "minimum_items_per_category": 1}],
            "retention": [{"concept_id": "letters", "path": str(tmp_path / "retention.jsonl"),
                           "sha256": "0" * 64, "minimum_accuracy": 1.0,
                           "minimum_items_per_category": 1}],
        },
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_lesson_config(path)
