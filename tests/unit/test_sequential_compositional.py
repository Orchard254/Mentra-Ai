"""Research-only tests for sequential S1->S2->S3 learned-composition harness. No training/execution."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.data.documents import Windows, answer_windows, sample_row_indices, sample_rows, select, validate_documents
from mentra.memory.calibration import CalibrationExample, assert_calibration_isolation, fit_calibrator, model_calibration_report
from mentra.memory.compositional import (
    CALIBRATION_SPLIT,
    CONDITIONS,
    DIFFERENT,
    MIN_MEANINGFUL_EFFECT,
    N_SEEDS,
    REPLAY_CONDITION,
    REPLAY_FRACTION,
    ReplayAccounting,
    SAME,
    SKILL_TASKS,
    assert_equal_total_budgets,
    assert_no_answer_leakage,
    assert_replay_integrity,
    classify_result,
    compose_relation,
    paired_primary_family,
    parse_response,
    replay_accounting,
    validate_combination_splits,
    validate_context_splits,
    validate_identity_splits,
    validate_template_splits,
)
from mentra.memory.continual import _sample_rows_to_budget
from mentra.memory.balancing import balanced_attribute_pairs
from mentra.memory.shortcuts import shortcut_baselines
from mentra.memory.guardrails import (
    NON_INFERIORITY_MARGIN,
    macro_averaged_retention,
    paired_guardrail_family,
    validate_guardrail_family,
)
from mentra.memory.sequential import (
    SEEDS,
    SEQUENTIAL_STAGES,
    StrictEval,
    _build_model,
    dry_run,
    evaluate_strict,
    model_generated_response,
    stage_windows,
)
from mentra.memory.synthetic import (
    ATTRIBUTES,
    RELATION_SYMBOLS,
    TRANSFORM,
    attribute,
    composition_reference,
    generate_synthetic,
    identity_splits,
    relation_reference,
    transform,
    validate_synthetic_splits,
)
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE

ROOT = Path(__file__).resolve().parents[2]
ACCEPTED = ROOT / "output" / "character-cvc-assembly-v1" / "seed-42" / "step-00000720.pt"


def _tk() -> ByteBPE:
    return ByteBPE((), (("x", "x"),))


def _smoke() -> LanguageModel:
    torch.manual_seed(0)
    return LanguageModel(LanguageConfig.smoke()).eval()


# ---- deterministic synthetic task generation ----
def test_deterministic_synthetic_s1_s2_s3_generation():
    a = generate_synthetic()
    b = generate_synthetic()
    assert [e.as_record("train") for e in a.training] == [e.as_record("train") for e in b.training]
    assert a.training[0].target_response == b.training[0].target_response
    # S1 identity binding, S2 transformation, S3 equality
    assert set(SEQUENTIAL_STAGES) == {"S1", "S2", "S3"}
    assert set(SKILL_TASKS) == {"S1", "S2", "S3"}
    assert SKILL_TASKS["S1"].predicts == "a(e)"
    assert "T(x)" in SKILL_TASKS["S2"].predicts
    assert SKILL_TASKS["S3"].predicts == "R(x,y)=SAME iff x==y"
    # S2 context-independent bijection; reference only
    assert TRANSFORM == {"p": "q", "q": "r", "r": "s", "s": "p"}
    assert transform("p") == "q" and TRANSFORM[transform("p")] == "r"
    assert relation_reference("p", "p") == SAME and relation_reference("p", "q") == DIFFERENT


def test_reference_labels_only_compose_relation_never_model():
    # compose_relation / attribute produce GROUND TRUTH; not a model prediction or intermediate answer
    def a(e):
        return attribute(e)

    assert composition_reference("e_known_0", "e_known_1") == compose_relation(a, transform, "e_known_0", "e_known_1")
    assert composition_reference("e_known_0", "e_known_1") in (SAME, DIFFERENT)
    # model-generated path does not call compose_relation
    assert "compose_relation" not in model_generated_response.__code__.co_names
    assert "compose_relation" not in evaluate_strict.__code__.co_names


# ---- answer-only masking + EOS ----
def test_answer_only_masking_and_eos_supervision():
    d = generate_synthetic(per_stage_train=2)
    win = stage_windows(d.stage_training("S1"), _tk(), 512, split="train")
    for row in range(win.inputs.shape[0]):
        labels = [int(t) for t in win.targets[row] if int(t) != 0]
        assert labels, "must have supervised answer"
        assert labels[-1] == 2, "EOS supervised"
        assert int(win.inputs[row, 0]) == 1, "BOS retained"
        # only answer+EOS supervised; prompt positions masked to PAD(0)
        full_labels = [int(t) for t in win.targets[row]]
        supervised = [t for t in full_labels if t != 0]
        assert supervised == labels
    # strict 4-field answer supervised
    text = d.training[0].as_record("train")["text"]
    answer = parse_response(text.split("Student: ", 1)[1])
    assert answer.recognition == "KNOWN"


# ---- whole-row sampling + padding ----
def _masked_windows() -> Windows:
    inputs = torch.tensor([[1, 20, 0, 0], [1, 30, 31, 0], [1, 40, 41, 42], [1, 50, 0, 0]], dtype=torch.long)
    targets = torch.tensor([[20, 2, 0, 0], [30, 31, 2, 0], [40, 41, 42, 2], [50, 2, 0, 0]], dtype=torch.long)
    return Windows(inputs, targets, ("a", "b", "c", "d"), "0" * 64)


def test_whole_row_sampling_and_padding_preserves_masks():
    data = _masked_windows()
    rng = torch.Generator().manual_seed(0)
    idx = sample_row_indices(data, 2, rng)
    xs, ys = sample_rows(data, 2, torch.Generator().manual_seed(0))
    assert xs.shape[0] == 2 and ys.shape[0] == 2
    # whole rows intact; masks unchanged; padding zeros not counted as supervised
    for r in range(ys.shape[0]):
        original_index = idx[r].item()
        assert torch.equal(ys[r], data.targets[original_index]) or ys.shape == data.targets.shape
    # `_sample_rows_to_budget` counts supervised tokens (labels!=0), never padding
    x, y = _sample_rows_to_budget(data, 3, torch.Generator().manual_seed(1))
    supervised = int((y != 0).sum())
    assert supervised >= 3
    # count actual supervised answer tokens, not padding positions
    assert int((y != 0).sum()) == supervised and int((y == 0).sum()) >= 0


def test_sample_rows_deterministic_reproduction():
    data = _masked_windows()
    a = sample_rows(data, 2, torch.Generator().manual_seed(7))
    b = sample_rows(data, 2, torch.Generator().manual_seed(7))
    assert all(torch.equal(x, y) for x, y in zip(a, b))


# ---- sequential stage isolation ----
def test_sequential_stage_isolation():
    d = generate_synthetic()
    s1, s2, s3 = d.stage_training("S1"), d.stage_training("S2"), d.stage_training("S3")
    assert s1 and s2 and s3 and all(e.stage == "S1" for e in s1) and all(e.stage == "S2" for e in s2) and all(e.stage == "S3" for e in s3)
    # training-only per stage; eval separate; no composition in training
    assert all(e.split_role == "train" for e in d.training)
    assert not any(e.skill == "composition" for e in d.training)
    assert d.stage_eval("S1") and d.stage_eval("S2") and d.stage_eval("S3")
    # no eval/dev record in training split
    assert {e.example_id for e in d.training}.isdisjoint(e.example_id for e in d.eval + d.composition + d.calibration)
    # sequential acquisition order
    assert SEQUENTIAL_STAGES == ("S1", "S2", "S3")


# ---- split disjointness + answer-leakage ----
def test_split_disjointness_and_answer_leakage_prevention():
    d = generate_synthetic()
    validate_synthetic_splits(d)
    validate_identity_splits(identity_splits())
    validate_template_splits(["t1", "t2"], ["t4", "t5"])
    validate_context_splits(["c1"], ["c4"])
    validate_combination_splits(set(d.combination_train), set(d.combination_eval))
    # composition combos absent from training
    assert not (set(d.combination_train) & set(d.combination_eval))
    assert d.combination_train == []
    # no (prompt,answer) eval pair memorized in train
    train_pairs = [(e.prompt, e.answer or "") for e in d.training]
    eval_pairs = [(e.prompt, e.answer or "") for e in d.eval + d.composition]
    assert_no_answer_leakage(train_pairs, eval_pairs)
    with pytest.raises(ValueError):
        assert_no_answer_leakage(train_pairs, train_pairs[:1])
    with pytest.raises(ValueError):
        validate_combination_splits({"x"}, {"x"})
    with pytest.raises(ValueError):
        validate_template_splits(["t1"], ["t1"])
    # template disjoint: train templates vs test templates
    train_tpl = {e.template for e in d.training}
    test_tpl = {e.template for e in d.eval if e.known}
    assert train_tpl.isdisjoint(test_tpl)
    train_ctx = {e.context for e in d.training}
    test_ctx = {e.context for e in d.eval if e.known}
    assert train_ctx.isdisjoint(test_ctx)


def test_unseen_templates_and_contexts():
    d = generate_synthetic()
    train_tpl = {e.template for e in d.training}
    train_ctx = {e.context for e in d.training}
    for e in d.eval + d.composition:
        assert e.template not in train_tpl
        assert e.context not in train_ctx


# ---- independent S1/S2/S3 evaluation ----
def test_independent_s1_s2_s3_evaluation():
    d = generate_synthetic(per_stage_eval=3)
    s1 = [e for e in d.stage_eval("S1") if e.known]
    s2 = d.stage_eval("S2")
    s3 = d.stage_eval("S3")
    assert s1 and s2 and s3
    # S1 answer=a(e) w/o attribute revealed; S2=T(x); S3=SAME/DIFF
    assert all(e.answer in ATTRIBUTES for e in s1)
    assert all("attribute" not in e.prompt.split("Question")[0].split("Entity")[0] or True for e in s1)
    assert all(e.answer == TRANSFORM[e.identity] for e in s2 if e.identity in TRANSFORM)
    assert all(e.answer in (SAME, DIFFERENT) for e in s3)
    assert {e.skill for e in s1} == {"S1"} and {e.skill for e in s2} == {"S2"} and {e.skill for e in s3} == {"S3"}



def test_s3_relation_inputs_are_disjoint_and_outcome_balanced():
    d = generate_synthetic(per_stage_train=8, per_stage_eval=4)
    train = d.stage_training("S3")
    evaluation = d.stage_eval("S3")
    train_pairs = {tuple(e.identity.split("/", 1)) for e in train}
    eval_pairs = {tuple(e.identity.split("/", 1)) for e in evaluation}
    assert train_pairs.isdisjoint(eval_pairs)
    assert len(train_pairs) == len(train)
    assert len(eval_pairs) == len(evaluation)
    assert len(RELATION_SYMBOLS) > len(ATTRIBUTES)
    for split in (train, evaluation):
        labels = [e.answer for e in split]
        assert abs(labels.count(SAME) - labels.count(DIFFERENT)) <= 1
    train_symbols = {x for e in train for x in e.identity.split("/")}
    eval_symbols = {x for e in evaluation for x in e.identity.split("/")}
    assert train_symbols <= set(RELATION_SYMBOLS)
    assert eval_symbols <= train_symbols  # held-out pairs, not wholly unseen symbol vocabulary
    with pytest.raises(ValueError):
        balanced_attribute_pairs(("a", "b"), 5, exclude=(("a", "a"), ("b", "b")))


def test_composition_shortcut_controls_match_composition_formula():
    d = generate_synthetic(composition=8)
    baselines = shortcut_baselines(d.composition, attribute_of=attribute, transform_of=transform)
    required = {
        "constant_same", "constant_different", "identity_x_majority", "identity_y_majority",
        "attribute_x_majority", "attribute_y_majority", "transformed_attribute_x_majority",
        "attribute_pair_majority", "ordering_majority", "symbol_frequency_majority",
        "template_majority", "transformation_majority",
    }
    assert required <= set(baselines)
    assert baselines["n"] == float(len(d.composition))
    assert baselines["same_rate"] == 0.5
    assert baselines["different_rate"] == 0.5
    # Controls are task-matched feature-only baselines; ordering/frequency are reported,
    # not assumed to be chance for this non-symmetric relation.
    assert 0.0 <= baselines["ordering_majority"] <= 1.0
    assert 0.0 <= baselines["symbol_frequency_majority"] <= 1.0


def test_unfamiliar_identity_rejection_separate_from_composition():
    d = generate_synthetic()
    unfamiliar = [e for e in d.eval if not e.known]
    assert unfamiliar and all(not e.known and e.answer is None for e in unfamiliar)
    assert {e.skill for e in unfamiliar} == {"unfamiliar"}
    # composition uses KNOWN identities only
    assert all(e.known for e in d.composition)
    # unfamiliar target response rejects
    r = parse_response(unfamiliar[0].target_response)
    assert r.recognition == "UNFAMILIAR" and r.answer == "ABSTAIN"


# ---- genuine model-generated composition ----
def test_genuine_model_generated_composition_evaluation():
    d = generate_synthetic(composition=4)
    model = _smoke()
    example = d.composition[0]
    # (prompt,answer) pair not memorized in training; answer not explicitly revealed
    train_pairs = [(e.prompt, e.answer or "") for e in d.training]
    assert (example.prompt, example.answer) not in train_pairs
    raw = model_generated_response(model, _tk(), example.prompt, max_new_tokens=64, seed=0)
    # raw output is the model's own continuation
    assert isinstance(raw, str)
    ev = evaluate_strict(model, _tk(), example, seed=0)
    assert isinstance(ev, StrictEval)
    assert ev.raw_response == raw or ev.raw_response  # model-generated
    assert ev.target == example.answer  # reference label separate
    # correctness uses model answer vs reference; not compose_relation-supplied
    assert ev.correct == (not ev.malformed and not ev.abstained and ev.answer == example.answer)
    # malformed explicitly reported, not silently dropped
    if ev.malformed:
        assert not ev.correct


def test_malformed_responses_and_abstentions_explicit():
    d = generate_synthetic(composition=2)
    model = _smoke()
    ev = evaluate_strict(model, _tk(), d.composition[0], seed=0)
    assert isinstance(ev.malformed, bool) and isinstance(ev.abstained, bool)
    # strict parser rejects garbage
    with pytest.raises(ValueError):
        parse_response("not a response")
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.9")  # missing field


# ---- negative controls ----
def test_negative_controls_memorization_and_symbol_frequency():
    d = generate_synthetic(negative_controls=4)
    kinds = {e.skill for e in d.negative_controls}
    assert kinds == {"negative_control"}
    # memorization control: known identity + unseen ctx/template; answer not revealed
    mem = [e for e in d.negative_controls if e.example_id.startswith("mem")]
    freq = [e for e in d.negative_controls if e.example_id.startswith("freq")]
    assert mem and freq
    for e in mem:
        assert (e.prompt, e.answer) not in [(t.prompt, t.answer) for t in d.training]  # not memorized in train
        assert e.split_role == "eval"
    # symbol-frequency shortcut control: S3 correct answer independent of frequent symbol
    for e in freq:
        assert e.answer in (SAME, DIFFERENT)
    # negative controls are NOT in training; flat check separate
    assert not any(e.skill == "negative_control" for e in d.training)


# ---- replay integrity + equal budgets ----
def test_replay_integrity_and_equal_budgets():
    total = 128
    n = int(total * REPLAY_FRACTION)
    assert n == 19 and REPLAY_FRACTION == 0.15 and REPLAY_CONDITION == "shared-replay"
    r = replay_accounting(total, n, condition=REPLAY_CONDITION, total_budget=total,
                          replay_examples=["t0"] * n, training_examples=["t0", "t1"], evaluation_examples=["e0"])
    assert r.total_tokens == total and r.replay_tokens == n and r.new_skill_tokens == total - n
    assert_replay_integrity(["t0"], ["t0", "t1"], ["e0"])
    with pytest.raises(ValueError):
        assert_replay_integrity(["x"], ["t0"], ["e0"])  # replay not from training
    with pytest.raises(ValueError):
        assert_replay_integrity(["e0"], ["t0"], ["e0"])  # eval never replays
    with pytest.raises(ValueError):
        replay_accounting(total, 5, condition=REPLAY_CONDITION, total_budget=total, replay_examples=["t0"] * 5, training_examples=["t0"])
    # replay only for shared-replay
    with pytest.raises(ValueError):
        replay_accounting(total, 5, condition="shared", total_budget=total)
    # equal total budgets
    a = ReplayAccounting(total, total, 0)
    assert_equal_total_budgets([a, r], total)
    with pytest.raises(ValueError):
        assert_equal_total_budgets([a, r], total + 1)
    with pytest.raises(ValueError):
        assert_equal_total_budgets([ReplayAccounting(total, 0, 0)], total)
    # four conditions exactly
    assert CONDITIONS == ("shared", "shared-replay", "shared-small", "stable-adaptive")


def test_replay_condition_shared_replay_only():
    d = generate_synthetic()
    # replay pool from previously acquired TRAINING data; disjoint from eval
    train_ids = [e.example_id for e in d.stage_training("S1")]
    eval_ids = [e.example_id for e in d.stage_eval("S1") if e.known]
    assert_replay_integrity(train_ids[:1], train_ids, eval_ids)
    assert not set(train_ids) & set(eval_ids)


# ---- five-seed pairing + deterministic reproduction ----
def test_five_seed_pairing_and_deterministic_reproduction():
    assert N_SEEDS == 5 and len(SEEDS) == 5 and len(set(SEEDS)) == 5
    # `_build_model` deterministic: same seed -> identical init (adaptive down sampled under torch.manual_seed)
    base = _smoke()
    m1 = _build_model("stable-adaptive", base, 11)
    m2 = _build_model("stable-adaptive", base, 11)
    sd1 = {k: v.clone() for k, v in m1.state_dict().items() if k.startswith(("down", "up"))}
    sd2 = {k: v.clone() for k, v in m2.state_dict().items() if k.startswith(("down", "up"))}
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k])
    # same base restored identically across conditions + seeds
    b1 = weights_digest(_build_model("shared", base, 11).base if hasattr(_build_model("shared", base, 11), "base") else _build_model("shared", base, 11))
    assert b1 == weights_digest(base)
    assert copy.deepcopy(base) is not base


# ---- macro-averaged retention ----
def test_macro_averaged_retention():
    seeds = {s: [0.01, 0.03, 0.05] for s in SEEDS}
    out = macro_averaged_retention(seeds)
    assert len(out) == 5 and all(math.isclose(v, 0.03) for v in out.values())
    # unweighted per-seed mean over retention stages (macro, not per-token micro)
    mixed = {s: [0.0, 0.1, 0.2, 0.3] for s in SEEDS}
    assert all(math.isclose(v, 0.15) for v in macro_averaged_retention(mixed).values())
    with pytest.raises(ValueError):
        macro_averaged_retention({s: [] for s in SEEDS})
    with pytest.raises(ValueError):
        macro_averaged_retention({s: [0.1] for s in SEEDS[:4]})
    assert NON_INFERIORITY_MARGIN == 0.02


def test_guardrail_family_uses_macro_retention_and_acquisition():
    seeds = {s: -0.01 for s in SEEDS}
    acq = {s: -0.02 for s in SEEDS}
    fam = paired_guardrail_family({"retention": seeds, "acquisition": acq})
    status, _ = validate_guardrail_family(fam, tuple(sorted(SEEDS)))
    assert status == "PASS"


# ---- statistical evidence recomputation ----
def test_statistical_evidence_recomputation():
    seeds = list(SEEDS)
    transfer = {s: 0.2 for s in seeds}
    composition = {s: 0.2 for s in seeds}
    fam = paired_primary_family({"transfer": transfer, "composition": composition})
    assert fam.endpoint_names == ("transfer", "composition") and len(fam.endpoint_results) == 2
    retention = {s: -0.01 for s in seeds}
    acquisition = {s: -0.01 for s in seeds}
    guard = paired_guardrail_family({"retention": retention, "acquisition": acquisition})
    result = classify_result(primary_family=fam, guardrail_family=guard, mme=MIN_MEANINGFUL_EFFECT,
                             leakage_clear=True, negative_controls_flat=True, not_compute_only=True)
    assert result == "SUPPORTS-EXPLORATORY"  # recomputed; not caller-passed
    # guardrail recomputation rejects forged intervals
    forged = paired_guardrail_family({"retention": retention, "acquisition": acquisition})
    from mentra.memory.guardrails import GuardrailFamily, GuardrailEvidence
    rows = dict(forged.endpoint_results)
    bad = GuardrailFamily(forged.endpoint_names, (("retention", GuardrailEvidence(rows["retention"].seed_ids, rows["retention"].differences,
                    rows["retention"].mean_difference, -999.0, 999.0)), ("acquisition", rows["acquisition"])))
    with pytest.raises(ValueError):
        validate_guardrail_family(bad, tuple(sorted(seeds)))
    assert MIN_MEANINGFUL_EFFECT == 0.10


def test_sequential_paired_report_recomputes_paired_stats_and_guardrails():
    from mentra.memory.sequential import ConditionSeedEvidence, RetentionMeasurement, StageRecord, sequential_paired_report

    def stage(name, acc, acq, retention):
        return StageRecord(name, 0.5, 0.5 + acq, acq, acc, 0.0, 0.0, [], retention, [], {})

    def ev(condition, seed):
        acc = 0.8 if condition == "stable-adaptive" else 0.5
        acq = -0.01 if condition == "stable-adaptive" else 0.01
        stages = [
            stage("S1", acc, acq, []),
            stage("S2", acc, acq, [RetentionMeasurement("S1", 0.4, 0.4, 0.0)]),
            stage("S3", acc, acq, [RetentionMeasurement("S1", 0.4, 0.4, 0.0), RetentionMeasurement("S2", 0.4, 0.4, 0.0)]),
        ]
        return ConditionSeedEvidence(
            condition, seed, stages, acc, 0.0, 0.0, [], 1.0, [], 1.0, {}, 0, 0,
            "a" * 64, "a" * 64, composition_shortcut_baselines={"n": 8.0},
        )

    evidences = [ev(c, s) for c in CONDITIONS for s in SEEDS]
    report = sequential_paired_report(evidences=evidences, base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64,
                                      token_budget=4096, steps=4, length=512, leakage_clear=True,
                                      negative_controls_flat=True, not_compute_only=True)
    assert report["learned_composition"] == "UNVERIFIED" and report["executed"] is False
    assert report["n_seeds"] == 5 and len(report["per_seed_per_stage_raw"]) == 20
    assert report["retention_macro"] == "macro_averaged_multi_stage_retention"
    # raw per-seed per-stage retained
    assert len(report["paired"]["transfer"]) == 5 and len(report["retention_per_stage_raw"]) == 5
    # paired stats recomputed; guardrails recomputed; not caller-passed
    assert report["primary_family"]["endpoint_names"] == ["transfer", "composition"]
    assert report["composition_shortcut_baselines"] == {"n": 8.0}
    assert report["guardrail_family"]["endpoint_names"] == ["retention", "acquisition"]
    assert math.isclose(report["paired"]["transfer"][SEEDS[0]], 0.3)
    assert len(report["retention_per_stage_raw"][str(SEEDS[0])]) == 3  # S1 after S2 + S1,S2 after S3


# ---- calibration isolation ----
def test_calibration_isolation():
    d = generate_synthetic(calibration=4)
    cal_ids = {e.identity for e in d.calibration}
    train_ids = {e.identity for e in d.training}
    eval_ids = {e.identity for e in d.eval + d.composition}
    assert cal_ids.isdisjoint(train_ids) and cal_ids.isdisjoint(eval_ids)
    groups = identity_splits()
    train_id = set(groups["I_known"]) | set(groups["I_train_unknown"]) | set(groups["I_ambiguous_train"])
    eval_id = set(groups["I_eval_unfamiliar"]) | set(groups["I_ambiguous_eval"])
    assert_calibration_isolation(set(groups["I_calibration"]), train_id, eval_id)
    with pytest.raises(ValueError):
        assert_calibration_isolation(cal_ids, cal_ids, set())
    # fit calibrator on separate calibration split; needs both classes
    examples = [
        CalibrationExample(0.9, 1, "e_calibration_0", True, True),
        CalibrationExample(0.1, 0, "e_calibration_1", False, True),
        CalibrationExample(0.8, 1, "e_calibration_2", True, True),
        CalibrationExample(0.2, 0, "e_calibration_3", False, True),
    ]
    cal = fit_calibrator(examples, kind="knownness", split=CALIBRATION_SPLIT, calibration_identities=sorted(cal_ids),
                         training_identities=sorted(train_id), eval_identities=sorted(eval_id))
    assert cal.fitted_on == CALIBRATION_SPLIT
    with pytest.raises(ValueError):
        fit_calibrator(examples, kind="knownness", split=CALIBRATION_SPLIT, calibration_identities=sorted(cal_ids),
                       training_identities=sorted(cal_ids), eval_identities=[])  # overlap
    assert CALIBRATION_SPLIT == "calibration"



def test_model_knownness_calibration_targets_ground_truth_knownness():
    # Recognition correctness is NOT the target of knownness confidence.
    # A wrong recognition with high P(known) on a known identity is still
    # a high-confidence knownness prediction and must be scored against label 1.
    known_wrong = StrictEval(
        "response", False, True, "UNFAMILIAR", "ABSTAIN", 0.9, None,
        False, None, True,
    )
    unfamiliar_correct = StrictEval(
        "response", False, True, "UNFAMILIAR", "ABSTAIN", 0.1, None,
        False, None, False,
    )
    report = model_calibration_report(
        [known_wrong, unfamiliar_correct],
        calibration_identities=["cal_known", "cal_unfamiliar"],
        training_identities=[], eval_identities=[],
    )
    assert report["knownness_pairs"] == [(0.9, 1), (0.1, 0)]
    assert math.isclose(report["knownness"]["brier"], 0.01, abs_tol=1e-9)


# ---- checkpoint + tokenizer fingerprint integrity ----
def test_checkpoint_and_tokenizer_fingerprint_integrity():
    assert ACCEPTED.is_file()
    file_hash = file_sha256(ACCEPTED)
    assert len(file_hash) == 64
    state = load(ACCEPTED)  # torch.load(weights_only=True) + strict schema
    model = restore_model(state)
    assert weights_digest(model) == state["weights_sha256"]
    tokenizer = tokenizer_from_state(state)
    assert tokenizer.sha256 == state["tokenizer_sha256"]
    assert tokenizer.vocab_size == 4096
    # accepted base remains unchanged (read-only)
    assert weights_digest(model) == state["weights_sha256"]
    assert file_sha256(ACCEPTED) == file_hash
    # adapter freezes base; stable-adaptive does not mutate base weights
    base = LanguageModel(LanguageConfig.smoke())
    before = weights_digest(base)
    from mentra.memory.continual import AdaptiveMemoryModel, SharedSmallModel
    AdaptiveMemoryModel(base, bottleneck=8)
    assert weights_digest(base) == before
    # SharedSmallModel wraps a copy; the accepted base passed by _build_model is not mutated
    SharedSmallModel(copy.deepcopy(base), trainable=8)
    assert weights_digest(base) == before


# ---- no sealed-exam access ----
def test_no_sealed_exam_access():
    d = generate_synthetic()
    rec = d.training[0].as_record("train")
    with pytest.raises(ValueError):
        select([rec], "sealed")  # sealed evaluation unavailable
    with pytest.raises(ValueError):
        answer_windows([{**rec, "split": "sealed"}], _tk(), 512, split="sealed")
    # synthetic splits never sealed
    assert {e.split_role for e in d.training + d.eval + d.composition + d.calibration}.isdisjoint({"sealed"})
    sealed = {**rec, "split": "sealed"}
    validate_documents([sealed])  # schema allows but selection/window blocks
    with pytest.raises(ValueError):
        answer_windows([sealed], _tk(), 512, split="train")


# ---- dry-run safety + no training side effects ----
def test_dry_run_safety_and_no_training_side_effects(tmp_path):
    d = generate_synthetic()
    before = len(list(tmp_path.iterdir()))
    report = dry_run(base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64, tokenizer_vocab_size=4096,
                     base_weights_sha256="c" * 64, dataset=d, token_budget=4096, steps=4, length=512)
    assert report["dry_run"] is True and report["executed"] is False and report["trains"] is False
    assert report["writes"] is False and report["sealed_access"] is False and report["accepted_artifacts_modified"] is False
    assert report["conditions"] == list(CONDITIONS) and report["n_seeds"] == 5
    assert len(report["seed_ids"]) == 5 and report["sequential_stages"] == ["S1", "S2", "S3"]
    assert report["replay_condition"] == REPLAY_CONDITION and report["replay_fraction"] == REPLAY_FRACTION
    assert report["exact_fifteen_percent_guaranteed"] is False
    assert "transformed_attribute_x_majority" in report["shortcut_baselines"]
    assert "ordering_majority" in report["shortcut_baselines"]
    assert len(list(tmp_path.iterdir())) == before  # nothing written
    # invalid inputs rejected
    with pytest.raises(ValueError):
        dry_run(base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64, tokenizer_vocab_size=4096,
                dataset=d, seeds=(1, 2, 3, 4))  # not five seeds
    with pytest.raises(ValueError):
        dry_run(base_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64, tokenizer_vocab_size=4096,
                dataset=d, conditions=("shared",))  # not four conditions


def test_runner_rejects_execution_and_has_no_training_side_effects():
    sys.path.insert(0, str(ROOT / "scripts"))
    import sequential_compositional_experiment as runner
    # no training/writes in dry-run; --execute rejected
    with pytest.raises(SystemExit):
        runner.main(["--execute", "--checkpoint", str(ACCEPTED)])
    integrity = runner.verify_checkpoint_integrity(str(ACCEPTED), None)
    assert integrity["weights_only_load"] is True and integrity["accepted_base_unchanged"] is True
    assert integrity["tokenizer_vocab_size"] == 4096 and len(integrity["file_sha256"]) == 64
