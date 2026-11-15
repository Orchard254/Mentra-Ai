"""Evidence-linked TRAIN-only, level-aware feedback dataset integrity."""
import json
from pathlib import Path

from mentra.data.documents import load_documents

ROOT = Path(__file__).resolve().parents[2]
FEEDBACK = ROOT / "data/curricula/english/feedback_readiness_v0.1.0"
CORPUS = ROOT / "data/curricula/english/academy_native_v05/documents.jsonl"
EVIDENCE = ROOT / "research/academy-first-lesson/results/raw/practice-before.json"
PARENT_SHA = "91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835"


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def test_feedback_is_evidence_linked_to_actual_train_failures():
    published = rows(FEEDBACK / "observed_train_feedback.jsonl")
    parent = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    corpus = {d["id"]: d for d in load_documents(CORPUS)}
    baseline = {x["id"]: x for x in parent["items"]}
    assert parent["weights_sha256"] == PARENT_SHA
    assert parent["split"] == "train"
    assert len(published) == len(baseline) == 6
    assert {p["source_practice_id"] for p in published} == set(baseline)
    for item in published:
        original = baseline[item["source_practice_id"]]
        doc = corpus[item["source_document_id"]]
        assert doc["split"] == original["split"] == "train"
        assert doc["sha256"] == item["source_document_sha256"] == original["source_sha256"]
        assert item["observed_prompt"] == original["prompt"]
        assert item["reference_answer"] == original["answer"]
        assert item["observed_continuation"] == original["output"]["continuation"] == ""
        assert item["observed_token_ids"] == original["output"]["token_ids"] == [2]
        assert item["observed_correct"] is original["correct"] is False
        assert item["recorded_accepted_weights_sha256"] == parent["weights_sha256"]
        assert item["NOT_PROVEN"] == "article_rule_misunderstood_or_grammar_error"
        assert item["not_canonical_lm_document"] is True
        assert item["not_development_or_examination"] is True
        assert [x["tier"] for x in item["teacher_explanations"]] == ["R0", "R1", "R2"]
        assert all(x["explanation"].strip() for x in item["teacher_explanations"])


def test_original_readiness_practice_is_not_fabricated_failure_or_exam():
    original = rows(FEEDBACK / "original_response_readiness_train.jsonl")
    assert len(original) == 12
    assert len({r["id"] for r in original}) == len(original)
    for sample in original:
        assert sample["observed_student_output"] is None
        assert sample["source_type"] == "new_original_assistant_authored_example_not_a_model_failure"
        assert sample["split"] == "train_practice_only"
        assert sample["exam_use_prohibited"] is True
        assert sample["expected_answer"].strip()
        assert sample["not_native_canonical_lm_document"] is True
