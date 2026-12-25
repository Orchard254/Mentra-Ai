from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mentra.data.documents import source_digest
from mentra.data.reasoning import PHASES, to_native_document
from mentra.evaluation.reasoning import (
    BUDGET_FIELDS, PHASE_KEYS, SEPARATOR, SPEC_SHA256, SPEC_VERSION, TEMPLATE_VERSION,
    compare_reviews, qualification_reasons, summarize_review, validate_training_plan, review_capture,
)
from mentra.inference.language import render_final_output
from mentra.tokenization.bpe import digest
from mentra.training.language import LanguageOptions, train


def document(identity, split):
    bodies = {key: "Task-specific work and outcome." for key, _ in PHASES}
    bodies[PHASE_KEYS[-1]] = "Answer."
    record = {"record_id": identity, "question": f"Task {identity}?", "source_document": identity,
              "phases": bodies}
    return to_native_document(record, split=split, storage_location="fixture")


def review(checkpoint, probe, ids, *, success=False, strict=True):
    return {
        "reviewed_by": "fixture reviewer", "checkpoint_sha256": checkpoint, "probe_sha256": probe,
        "capture_sha256": "a" * 64, "split": "development", "strict_format": strict, "template_version": TEMPLATE_VERSION,
        "items": [{"id": i, "format_ok": success, "language": "en", "stress_case": "clean",
                   "phases": dict.fromkeys(PHASE_KEYS, success),
                   "evidence": dict.fromkeys(PHASE_KEYS, "fixture evidence"),
                   "primary_failure": None if success else PHASE_KEYS[0],
                   "validation_claimed_pass": False} for i in ids],
    }


@pytest.fixture
def planned():
    train_docs = [document("MENTRA-001", "train")]
    dev_docs = [document("DEV-001", "development")]
    docs = train_docs + dev_docs
    tok = SimpleNamespace(sha256="b" * 64)
    origin = {"parent": {"sha256": "c" * 64, "weights_sha256": "d" * 64}, "protocol": {}}
    options = LanguageOptions(stages=("reasoning",), phase_balanced=True, sequence_length=8192)
    plan = {
        "schema": "mentra-reasoning-plan-v1", "stage": "scaffold",
        "specification_version": SPEC_VERSION, "template_version": TEMPLATE_VERSION,
        "specification_sha256": SPEC_SHA256, "separator": SEPARATOR,
        "dataset_version": "fixture", "test_version": "test-fixture",
        "dataset_manifest_sha256": "e" * 64, "sealed_records_sha256": "f" * 64,
        "review_audit_sha256": "a" * 64, "reviewed_by": "fixture reviewer",
        "factual_review_passed": True, "duplicate_review_passed": True, "family_review_passed": True, "handoff_review_passed": True,
        "tokenizer_sha256": tok.sha256, "parent_checkpoint_sha256": "c" * 64,
        "parent_weights_sha256": "d" * 64, "original_baseline_checkpoint_sha256": "c" * 64,
        "training_ids": ["MENTRA-001"], "development_ids": ["DEV-001"],
        "train_sha256": source_digest(train_docs), "development_sha256": source_digest(dev_docs),
        "budget": {k: getattr(options, k) for k in BUDGET_FIELDS},
        "problem_families": [{"id": x["id"], "split": x["split"], "family": x["id"], "sha256": x["sha256"]}
                             for x in docs] + [{"id": "TEST-001", "split": "sealed", "family": "independent",
                                               "sha256": "9" * 64}],
        "exit_thresholds": {"format": 1, **dict.fromkeys(PHASE_KEYS, .8)},
        "baseline": review("c" * 64, source_digest(dev_docs), ["DEV-001"]),
    }
    return plan, options, docs, train_docs, dev_docs, origin, tok


def test_scaffold_readiness_and_recovery(planned):
    validate_training_plan(*planned)
    plan, options, docs, tr, dev, origin, tok = planned
    origin["protocol"]["reasoning_plan"] = plan
    validate_training_plan(plan, options, docs, tr, dev, origin, tok, recovering=True)


@pytest.mark.parametrize("field,value", [
    ("factual_review_passed", False), ("handoff_review_passed", False), ("specification_sha256", "0" * 64),
    ("parent_weights_sha256", "0" * 64), ("train_sha256", "0" * 64), ("stage", "full"),
    ("problem_families", []), ("baseline", {}), ("budget", {}),
])
def test_readiness_rejects_missing_or_wrong_receipts(planned, field, value):
    plan, *args = planned
    plan[field] = value
    with pytest.raises(ValueError):
        validate_training_plan(plan, *args)


def test_family_leakage_and_sealed_input_are_blocked(planned):
    plan, options, docs, tr, dev, origin, tok = planned
    plan["problem_families"][-1]["family"] = "mentra-001"
    with pytest.raises(ValueError, match="leakage"):
        validate_training_plan(plan, options, docs, tr, dev, origin, tok)
    plan["problem_families"][-1]["family"] = "independent"
    with pytest.raises(ValueError, match="sealed"):
        validate_training_plan(plan, options, docs + [document("TEST-001", "sealed")], tr, dev, origin, tok)


def test_plan_options_and_parent_stage_are_frozen(planned):
    plan, options, docs, tr, dev, origin, tok = planned
    with pytest.raises(ValueError, match="budget"):
        validate_training_plan(plan, replace(options, total_steps=options.total_steps + 1), docs, tr, dev, origin, tok)
    plan["stage"] = "full"
    plan["baseline"]["strict_format"] = False
    origin["protocol"]["reasoning_plan"] = {**deepcopy(plan), "stage": "scaffold"}
    validate_training_plan(plan, options, docs, tr, dev, origin, tok)


def test_format_and_competence_are_distinct_and_severe_failures_count(planned):
    plan = planned[0]
    baseline = plan["baseline"]
    candidate = review("1" * 64, plan["development_sha256"], plan["development_ids"], success=True)
    item = candidate["items"][0]
    item["phases"][PHASE_KEYS[-1]] = False
    item["primary_failure"] = PHASE_KEYS[-1]
    item["validation_claimed_pass"] = True
    score = summarize_review(candidate)
    assert score["format_accuracy"] == 1
    assert score["phase_accuracy"][PHASE_KEYS[-1]] == 0
    assert score["severe_validation_failures"] == 1
    q = {"plan_sha256": digest(plan), "reasoning_review": candidate}
    # Scaffold format is checked independently of competency.
    assert qualification_reasons(plan, q, "1" * 64)[0] == []
    plan["stage"] = "full"
    baseline["strict_format"] = candidate["strict_format"] = False
    q["plan_sha256"] = digest(plan)
    reasons, results = qualification_reasons(plan, q, "1" * 64)
    assert "reasoning_severe_validation_failure" in reasons
    assert "reasoning_final_correctness_did_not_improve" in reasons
    assert "reasoning_phase_exit_failed:final_answer" in reasons
    assert results["candidate"]["format_accuracy"] == 1
    item["phases"][PHASE_KEYS[-1]] = True
    item["primary_failure"] = None
    assert qualification_reasons(plan, q, "1" * 64)[0] == []
    assert qualification_reasons(plan, q, "2" * 64)[0]


def test_review_rejects_missing_evidence_and_reports_regressions(planned):
    baseline = planned[0]["baseline"]
    candidate = deepcopy(baseline)
    candidate["items"][0]["evidence"].pop(PHASE_KEYS[0])
    with pytest.raises(ValueError, match="evidence"):
        summarize_review(candidate)
    candidate = review("1" * 64, baseline["probe_sha256"], ["DEV-001"], success=True)
    assert compare_reviews(candidate, baseline)["phase_changes"][PHASE_KEYS[0]] == -1
    assert compare_reviews(candidate, baseline)["category_changes"]["language:en"][PHASE_KEYS[0]] == -1
    candidate["items"][0]["stress_case"] = "different"
    with pytest.raises(ValueError, match="scope"):
        compare_reviews(candidate, baseline)


def test_review_capture_uses_actual_format_not_reviewer_claim(tmp_path, planned):
    import json
    baseline = planned[0]["baseline"]
    raw = {k: baseline[k] for k in ("checkpoint_sha256", "probe_sha256", "split", "strict_format", "template_version")}
    raw["items"] = [{"id": "DEV-001", "format_ok": False, "language": "en",
                     "stress_case": "clean", "private_trace": "private text"}]
    p = tmp_path / "capture.json"
    p.write_text(json.dumps(raw))
    judgment = deepcopy(baseline["items"])
    judgment[0]["format_ok"] = True
    result = review_capture(p, judgment, "reviewer")
    assert result["template_version"] == TEMPLATE_VERSION
    assert not result["items"][0]["format_ok"]
    assert "private text" not in json.dumps(result)


def test_strict_scaffold_renderer_keeps_legacy_compatibility():
    trajectory = "\n\n".join(f"{label}:\nBody." for _, label in PHASES)
    assert render_final_output(trajectory) == "Body."
    with pytest.raises(ValueError, match="PHASE OUTPUT"):
        render_final_output(trajectory, strict=True)


def test_production_train_refuses_missing_plan_before_gpu(monkeypatch, tmp_path, planned):
    from mentra.tokenization.bpe import ByteBPE
    from mentra.training import language
    from pathlib import Path
    fixture = Path(__file__).parents[1] / "fixtures" / "mentra-frozen-tokenizer.json"
    tokenizer = ByteBPE.load(fixture)
    def unexpected_preflight(**kwargs):
        pytest.fail("GPU preflight must not run without reviewed plan")
    monkeypatch.setattr(language, "preflight_t4", unexpected_preflight)
    _, options, docs, *_ = planned
    options = replace(options, allow_new_sources_with_frozen_tokenizer=True)
    with pytest.raises(ValueError, match="reviewed v3.0"):
        train(docs, tokenizer, tmp_path, options)
    assert not list(tmp_path.iterdir())


def test_missing_phase_review_does_not_advance_accepted_ledger(tmp_path, monkeypatch, planned):
    from mentra.curriculum import planner
    parent = {"digest": "parent", "checkpoint_sha256": "c" * 64, "weights_sha256": "d" * 64}
    parent_file = tmp_path / "accepted.json"
    parent_file.write_text("untouched")
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"disposable fixture")
    plan = planned[0]
    state = {"lesson_id": "V2/Reasoning/scaffold", "protocol": {"stages": ("reasoning",),
             "reasoning_plan": plan}, "config": {"profile": "student"},
             "parent": {"sha256": parent["checkpoint_sha256"]},
             "initial_weights_sha256": parent["weights_sha256"], "weights_sha256": "f" * 64}
    monkeypatch.setattr(planner, "verdict", lambda *args: (True, []))
    monkeypatch.setattr(planner, "accepted", lambda *args: parent)
    monkeypatch.setattr(planner, "_lesson_qualification_reasons", lambda *args: [])
    result = planner.record_decision(tmp_path, checkpoint, state, before={}, after={},
                                    policy=planner.RetentionPolicy(), parent=parent,
                                    qualification={"plan_sha256": digest(plan)})
    assert result["status"] == "rejected"
    assert "missing_or_invalid_reasoning_review" in result["reasons"]
    assert parent_file.read_text() == "untouched"

def test_review_version_mismatch_is_rejected(planned):
    plan = planned[0]
    plan["baseline"]["template_version"] = "v2.4"
    with pytest.raises(ValueError, match="baseline review must use"):
        validate_training_plan(*planned)
    candidate = deepcopy(plan["baseline"])
    candidate["template_version"] = TEMPLATE_VERSION
    with pytest.raises(ValueError, match="scope"):
        compare_reviews(plan["baseline"], candidate)

def test_v25_marker_policy_rejects_stale_native_rows_in_both_splits(planned):
    plan, options, docs, tr, dev, origin, tok = planned
    for split in ("train", "development"):
        rows = [document("MENTRA-001", "train"), document("DEV-001", "development")]
        identity = rows[0 if split == "train" else 1]["id"]
        phases = {key: "Task-specific work." + ("\nPHASE OUTPUT Old marker." if i < 5 else "")
                  for i, (key, _) in enumerate(PHASES)}
        marked = to_native_document({"record_id": identity, "question": "Task?", "source_document": identity,
                                     "phases": phases}, split=split, storage_location="fixture")
        rows[0 if split == "train" else 1] = marked
        revised = deepcopy(plan)
        revised["train_sha256"] = source_digest(rows[:1])
        revised["development_sha256"] = source_digest(rows[1:])
        revised["baseline"]["probe_sha256"] = revised["development_sha256"]
        revised["problem_families"][0 if split == "train" else 1]["sha256"] = marked["sha256"]
        with pytest.raises(ValueError, match="prohibits PHASE OUTPUT"):
            validate_training_plan(revised, options, rows, rows[:1], rows[1:], origin, tok)
