"""Dataset-free tests for the reviewed sequential compositional-learning harness."""
from __future__ import annotations

import math

import pytest

from mentra.memory.compositional import (
    ABSTAIN, ALPHA, CALIBRATION_SPLIT, COMB_EVAL, COMB_TRAIN, CONDITIONS, DIFFERENT, EXPLORATORY,
    FALSIFIES, I_AMBIGUOUS_EVAL, I_AMBIGUOUS_TRAIN, I_CALIBRATION, I_EVAL_UNFAMILIAR, I_KNOWN,
    I_TRAIN_UNKNOWN, KNOWN, MIN_MEANINGFUL_EFFECT, NO_CONFIDENCE, N_SEEDS, PRIMARY_LEFT,
    PRIMARY_RIGHT, REHEARSAL_BENCHMARK, FULL_MODEL_REFERENCE, REPLAY_CONDITION, REPLAY_FRACTION,
    SAME, TPL_TEST, TPL_TRAIN, UNCERTAIN, UNFAMILIAR, UNDERPOWERED, RecognitionRecord, SkillTask,
    alpha_adj_family, answer_accuracy, apply_calibrator, assert_disjoint, assert_no_answer_leakage,
    calibration_metrics, classify_result, compose_relation, comparison_hierarchy, d_z,
    false_acceptance, fit_calibrator, format_response, holm_adjust, is_known_answer,
    is_reject_unfamiliar, make_response, paired_differences, paired_power, paired_variance,
    parse_response, recognition_metrics, relation_operator, replay_accounting, required_paired_n,
    validate_combination_splits, validate_identity_splits, validate_template_splits, SKILL_TASKS,
)


def test_s3_relation_operator_is_consistent_same_different():
    assert relation_operator("p", "p") == SAME
    assert relation_operator("p", "q") == DIFFERENT
    assert relation_operator(1, 1) == SAME and relation_operator(1, 2) == DIFFERENT
    # consistent training + eval operator: a(e_x)=p, a(e_y)=p -> SAME (not mismatch)
    assert relation_operator("p", "p") == SAME
    # S3 is a direct operator over ATTRIBUTES, not over identities
    assert SKILL_TASKS["S3"].training_input == "attribute pair (x, y)"
    assert SKILL_TASKS["S3"].predicts == "R(x,y)=SAME iff x==y"


def test_illustrative_composition_requires_s1_s2_s3_unseen_combination():
    # synthetic, NOT a dataset: A={p,q,r,s}; T: p->q; known e_x,e_y; a(e_x)=p,a(e_y)=p
    A = {"e_x": "p", "e_y": "p"}
    def a(e): return A[e]
    def T(v): return {"p": "q", "q": "r", "r": "s", "s": "p"}[v]
    # consistent S3 training example: R(p,p)=SAME ; R(p,q)=DIFFERENT
    assert relation_operator("p", "p") == SAME and relation_operator("p", "q") == DIFFERENT
    # unseen composed: R(T(a(e_x)), a(e_y)) == R(q,p) == DIFFERENT ; needs S1+S2+S3
    assert compose_relation(a, T, "e_x", "e_y") == DIFFERENT
    # drop S2 (no transform): R(p,p)=SAME -> wrong ; drop S1: cannot get attributes
    assert relation_operator(a("e_x"), a("e_y")) == SAME
    assert compose_relation(a, T, "e_x", "e_y") != relation_operator(a("e_x"), a("e_y"))


def test_response_protocol_two_confidences_and_abstain():
    r = make_response(KNOWN, "p", 0.9, 0.8)
    assert is_known_answer(r) and r.answer_confidence == 0.8 and r.knownness_confidence == 0.9
    text = format_response(r)
    assert "KNOWNNESS_CONFIDENCE" in text and "ANSWER_CONFIDENCE" in text
    assert parse_response(text) == r
    # unfamiliar -> ABSTAIN ; answer confidence '-' ; rejection independent of answer confidence
    u = make_response(UNFAMILIAR, ABSTAIN, 0.1, None)
    assert is_reject_unfamiliar(u) and not is_known_answer(u)
    assert format_response(u).endswith(NO_CONFIDENCE)
    assert parse_response(format_response(u)) == u
    # uncertain is not unfamiliar
    c = make_response(UNCERTAIN, ABSTAIN, 0.4, None)
    assert not is_reject_unfamiliar(c)
    # knownness vs answer confidence are separate fields
    assert r.knownness_confidence != r.answer_confidence


def test_response_protocol_rejects_bad():
    with pytest.raises(ValueError):
        make_response(UNFAMILIAR, ABSTAIN, 0.5, 0.5)   # no answer -> answer conf must be '-'
    with pytest.raises(ValueError):
        make_response(KNOWN, "p", 1.5, 0.5)            # knownness out of range
    with pytest.raises(ValueError):
        make_response(KNOWN, "p", 0.9, 1.2)            # answer conf out of range
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.9")  # missing field


def test_identity_exposure_separate_from_template_exposure_and_disjoint():
    groups = {
        I_KNOWN: ["e_x", "e_y"], I_TRAIN_UNKNOWN: ["u1"], I_EVAL_UNFAMILIAR: ["z9"],
        I_AMBIGUOUS_TRAIN: ["a1"], I_AMBIGUOUS_EVAL: ["a2"], I_CALIBRATION: ["c1"],
    }
    validate_identity_splits(groups)
    # known identity in training AND eval on unseen template is allowed; template axes separate
    validate_template_splits([TPL_TRAIN], [TPL_TEST])
    validate_combination_splits([COMB_TRAIN], [COMB_EVAL])
    # calibration identities disjoint from training + final eval identities incl. unfamiliar
    bad = dict(groups)
    bad[I_CALIBRATION] = ["e_x"]
    with pytest.raises(ValueError):
        validate_identity_splits(bad)
    bad2 = dict(groups)
    bad2[I_CALIBRATION] = ["z9"]
    with pytest.raises(ValueError):
        validate_identity_splits(bad2)
    # training-time unknown disjoint from held-out unfamiliar
    bad3 = dict(groups)
    bad3[I_TRAIN_UNKNOWN] = ["z9"]
    with pytest.raises(ValueError):
        validate_identity_splits(bad3)
    # template + combination leakage rejected
    with pytest.raises(ValueError):
        validate_template_splits([TPL_TRAIN], [TPL_TRAIN])
    with pytest.raises(ValueError):
        validate_combination_splits([COMB_TRAIN], [COMB_TRAIN])
    with pytest.raises(ValueError):
        assert_disjoint("x", {"e"}, {"e"})


def test_no_answer_or_identity_leakage():
    train = [("ctx", SAME), ("a", "p")]
    assert_no_answer_leakage(train, [("other", DIFFERENT)])   # shared label SAME not 'leakage'
    with pytest.raises(ValueError):
        assert_no_answer_leakage(train, [("ctx", SAME)])      # memorized (context,answer) pair


def test_recognition_and_answer_evaluated_independently():
    known = RecognitionRecord(True, make_response(KNOWN, "p", 0.95, 0.99))
    unknown = RecognitionRecord(False, make_response(UNFAMILIAR, ABSTAIN, 0.05, None))
    m = recognition_metrics([known, unknown])
    assert m["recognition_accuracy"] == 1.0 and m["false_acceptance_rate"] == 0.0
    assert m["false_rejection_rate"] == 0.0 and m["auroc_knownness"] == 1.0
    # answer correctness conditional on answering known, separate from rejection
    assert answer_accuracy([("p", known.response)]) == 1.0
    assert answer_accuracy([("q", known.response)]) == 0.0
    # false acceptance: unfamiliar not rejected
    fa = false_acceptance([RecognitionRecord(False, make_response(KNOWN, "p", 0.9, 0.9))])
    assert fa == 1.0


def test_calibration_two_dimensions_separate_split_only():
    # fit ONLY on separate `calibration` split
    with pytest.raises(ValueError):
        fit_calibrator([(0.5, 1)], kind="knownness", split="final_eval")
    knownness = fit_calibrator([(0.1, 0), (0.9, 1), (0.8, 1), (0.2, 0)], kind="knownness", split=CALIBRATION_SPLIT)
    answer = fit_calibrator([(0.9, 1), (0.8, 1), (0.1, 0)], kind="answer", split=CALIBRATION_SPLIT)
    assert knownness.kind == "knownness" and answer.kind == "answer" and knownness is not answer
    assert knownness.fitted_on == answer.fitted_on == CALIBRATION_SPLIT
    p = apply_calibrator(knownness, 0.95)
    assert 0.0 <= p <= 1.0
    # separate metrics; no fitting on eval labels
    metrics = calibration_metrics([(0.9, 1), (0.1, 0), (0.8, 1), (0.2, 0)])
    assert set(metrics) == {"brier", "ece", "n"} and metrics["n"] == 4.0
    assert CALIBRATION_SPLIT == "calibration"


def test_replay_accounting_new_vs_replay_tokens_equal_total():
    total = 128
    # non-replay conditions: replay=0
    a = replay_accounting(total, 0, condition="stable-adaptive")
    assert a.replay_tokens == 0 and a.new_skill_tokens == total and a.total_tokens == total
    # shared-replay: within budget 0.15, total equal, report separately
    r = replay_accounting(total, int(total * REPLAY_FRACTION), condition=REPLAY_CONDITION)
    assert r.replay_tokens == 19 and r.new_skill_tokens == total - 19 and r.total_tokens == total
    assert REPLAY_FRACTION == 0.15 and REPLAY_CONDITION == "shared-replay"
    with pytest.raises(ValueError):
        replay_accounting(total, 5, condition="shared")            # only shared-replay may replay
    with pytest.raises(ValueError):
        replay_accounting(total, 5, condition=REPLAY_CONDITION)    # must keep total equal w/ 0.15


def test_comparison_hierarchy():
    h = comparison_hierarchy()
    assert h["primary_architectural"] == f"{PRIMARY_LEFT} vs {PRIMARY_RIGHT}"
    assert PRIMARY_LEFT == "stable-adaptive" and PRIMARY_RIGHT == "shared-small"
    assert FULL_MODEL_REFERENCE == "shared" and REHEARSAL_BENCHMARK == "shared-replay"
    assert h["not_required_to_beat_replay_every_endpoint"] is True
    assert h["transfer_composition_separate_from_retention"] is True
    assert CONDITIONS == ("shared", "shared-replay", "shared-small", "stable-adaptive")


def test_absolute_mme_not_dz_and_paired_variance_power_holm():
    assert MIN_MEANINGFUL_EFFECT == 0.10 and N_SEEDS == 5 and ALPHA == 0.05
    diffs = [0.30, -0.10, 0.25, 0.05, 0.15]
    d = paired_differences([1.0] * 5, [1.0 - x for x in diffs])
    assert len(d) == 5
    var = paired_variance(d)
    sd = math.sqrt(var)
    assert var == pytest.approx(sum((x - sum(d) / 5) ** 2 for x in d) / 4)
    # absolute MME separate from standardized d_z; can't convert without sd_d
    assert d_z(d) == pytest.approx((sum(d) / 5) / sd)
    assert MIN_MEANINGFUL_EFFECT != d_z(d)
    # power uses absolute MME / sd_d, NOT d_z=0.5 interchangeably
    n_needed = required_paired_n(MIN_MEANINGFUL_EFFECT, sd, alpha_adj=alpha_adj_family(ALPHA, 4))
    assert n_needed > N_SEEDS                      # n=5 typically underpowered
    k = alpha_adj_family(ALPHA, 4)
    assert k == ALPHA / 4                          # multiple primary endpoints reduce per-test alpha
    power5 = paired_power(MIN_MEANINGFUL_EFFECT, sd, N_SEEDS, alpha_adj=k)
    assert 0.0 <= power5 <= 1.0
    adj = holm_adjust({"transfer": 0.01, "composition": 0.04, "retention": 0.03, "unknown": 0.20})
    assert adj["transfer"] <= adj["composition"] <= 1.0
    # p<0.05 not proof; underpowered distinct from falsified
    label = classify_result(effect_abs=0.12, mme=MIN_MEANINGFUL_EFFECT, adjusted_significant=True,
                            achieved_power=0.4, consistent_sign=True, non_inferior_acquisition=True,
                            no_worse_retention=True, leakage_clear=True, negative_controls_flat=True,
                            not_compute_only=True, powered=False)
    assert label == UNDERPOWERED
    # non-significance with adequate power + no effect -> not automatically FALSIFIES unless powered
    assert classify_result(effect_abs=0.0, mme=MIN_MEANINGFUL_EFFECT, adjusted_significant=False,
                           achieved_power=0.9, consistent_sign=False, non_inferior_acquisition=True,
                           no_worse_retention=True, leakage_clear=True, negative_controls_flat=True,
                           not_compute_only=True, powered=True) == "WEAKENS"
    # leakage -> not support
    assert classify_result(effect_abs=0.5, mme=MIN_MEANINGFUL_EFFECT, adjusted_significant=True,
                           achieved_power=0.95, consistent_sign=True, non_inferior_acquisition=True,
                           no_worse_retention=True, leakage_clear=False, negative_controls_flat=True,
                           not_compute_only=True, powered=True) == FALSIFIES


def test_reviewer_fixes_nan_power_f1_calibration_isolation():
    # NaN achieved_power must not become SUPPORTS-EXPLORATORY
    assert classify_result(effect_abs=0.5, mme=MIN_MEANINGFUL_EFFECT, adjusted_significant=True,
                           achieved_power=float("nan"), consistent_sign=True, non_inferior_acquisition=True,
                           no_worse_retention=True, leakage_clear=True, negative_controls_flat=True,
                           not_compute_only=True, powered=True) == UNDERPOWERED
    # calibration identities disjoint from training + final eval (incl unfamiliar)
    calibrated = fit_calibrator([(0.9, 1), (0.1, 0)], kind="knownness", split=CALIBRATION_SPLIT,
                                calibration_identities=["c1"], training_identities=["e_x"],
                                eval_identities=["z9"])
    assert calibrated.fitted_on == CALIBRATION_SPLIT
    with pytest.raises(ValueError):
        fit_calibrator([(0.9, 1), (0.1, 0)], kind="knownness", split=CALIBRATION_SPLIT,
                       calibration_identities=["z9"], eval_identities=["z9"])
    # f1_unfamiliar standard F1 with UNFAMILIAR positive; known->UNCERTAIN not 'fp_unfamiliar'
    recs = [
        RecognitionRecord(False, make_response(UNFAMILIAR, ABSTAIN, 0.1, None)),   # tp_u
        RecognitionRecord(True, make_response(KNOWN, "p", 0.9, 0.9)),                # ok known
        RecognitionRecord(True, make_response(UNFAMILIAR, ABSTAIN, 0.2, None)),     # fp_u (known->UNFAMILIAR)
    ]
    f1 = recognition_metrics(recs)["f1_unfamiliar"]
    assert f1 == pytest.approx(2 * (1 / 2) * 1 / ((1 / 2) + 1))
    # Holm validates p-values
    with pytest.raises(ValueError):
        holm_adjust({"x": float("nan")})
    with pytest.raises(ValueError):
        holm_adjust({"x": 1.5})


def test_exploratory_not_confirmatory_and_skill_structure():
    assert EXPLORATORY == "exploratory"
    assert isinstance(SKILL_TASKS["S1"], SkillTask)
    assert set(SKILL_TASKS) == {"S1", "S2", "S3"}
    assert SKILL_TASKS["S1"].reusable_component.startswith("identity")
    assert SKILL_TASKS["S2"].reusable_component.startswith("context-independent")
    assert SKILL_TASKS["S3"].reusable_component.startswith("relation operator")
