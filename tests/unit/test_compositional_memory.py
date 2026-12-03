"""Dataset-free tests for the reviewed sequential compositional-learning harness."""

from __future__ import annotations

import math

import pytest

from mentra.memory.compositional import (
    ABSTAIN,
    ALPHA,
    CALIBRATION_SPLIT,
    COMB_EVAL,
    COMB_TRAIN,
    CONDITIONS,
    DIFFERENT,
    EXPLORATORY,
    CTX_TEST,
    CTX_TRAIN,
    CalibrationExample,
    FALSIFIES,
    I_AMBIGUOUS_EVAL,
    I_AMBIGUOUS_TRAIN,
    I_CALIBRATION,
    I_EVAL_UNFAMILIAR,
    I_KNOWN,
    I_TRAIN_UNKNOWN,
    KNOWN,
    MIN_MEANINGFUL_EFFECT,
    NO_CONFIDENCE,
    N_SEEDS,
    POWER,
    PRIMARY_LEFT,
    PRIMARY_RIGHT,
    REHEARSAL_BENCHMARK,
    FULL_MODEL_REFERENCE,
    PairedTestResult,
    REPLAY_CONDITION,
    REPLAY_FRACTION,
    SAME,
    TPL_TEST,
    TPL_TRAIN,
    UNCERTAIN,
    UNFAMILIAR,
    UNDERPOWERED,
    WEAKENS,
    RecognitionRecord,
    SkillTask,
    ReplayAccounting,
    alpha_adj_family,
    answer_accuracy,
    apply_calibrator,
    assert_disjoint,
    assert_equal_total_budgets,
    assert_no_answer_leakage,
    assert_replay_integrity,
    calibration_metrics,
    classify_result,
    compose_relation,
    comparison_hierarchy,
    d_z,
    false_acceptance,
    fit_calibrator,
    format_response,
    holm_adjust,
    is_known_answer,
    is_reject_unfamiliar,
    make_response,
    paired_differences,
    paired_power,
    paired_t_result,
    paired_variance,
    parse_response,
    recognition_metrics,
    relation_operator,
    replay_accounting,
    required_paired_n,
    risk_coverage,
    validate_combination_splits,
    validate_context_splits,
    validate_identity_splits,
    validate_template_splits,
    SKILL_TASKS,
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

    def a(e):
        return A[e]

    def T(v):
        return {"p": "q", "q": "r", "r": "s", "s": "p"}[v]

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
        make_response(UNFAMILIAR, ABSTAIN, 0.5, 0.5)  # no answer -> answer conf must be '-'
    with pytest.raises(ValueError):
        make_response(KNOWN, "p", 1.5, 0.5)  # knownness out of range
    with pytest.raises(ValueError):
        make_response(KNOWN, "p", 0.9, 1.2)  # answer conf out of range
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.9")  # missing field


def test_unknown_protocol_and_confidence_strict():
    # UNFAMILIAR + UNCERTAIN must produce ABSTAIN ; KNOWN needs valid non-abstaining answer
    with pytest.raises(ValueError):
        make_response(UNFAMILIAR, "p", 0.1, None)
    with pytest.raises(ValueError):
        make_response(UNCERTAIN, "p", 0.4, None)
    with pytest.raises(ValueError):
        make_response(KNOWN, ABSTAIN, 0.9, None)
    with pytest.raises(ValueError):
        make_response(KNOWN, ABSTAIN, 0.9, 0.9)
    with pytest.raises(ValueError):
        make_response(KNOWN, NO_CONFIDENCE, 0.9, 0.9)
    with pytest.raises(ValueError):
        make_response(KNOWN, "", 0.9, 0.9)
    with pytest.raises(ValueError):
        make_response(KNOWN, " ", 0.9, 0.9)
    with pytest.raises(ValueError):
        make_response(KNOWN, UNFAMILIAR, 0.9, 0.9)
    # numeric when answering + exactly '-' when abstaining
    with pytest.raises(ValueError):
        make_response(KNOWN, "p", 0.9, None)
    # valid unknown still rejected answer-confidence numeric
    assert make_response(UNFAMILIAR, ABSTAIN, 0.1, None).answer == ABSTAIN
    for bad in ("", " ", "-", "nan", "NaN", "inf", "1e999", "x", "true", "null"):
        with pytest.raises(ValueError):
            parse_response(f"RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.9\nANSWER_CONFIDENCE: {bad}")
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: UNFAMILIAR\nANSWER: ABSTAIN\nKNOWNNESS_CONFIDENCE: 0.1\nANSWER_CONFIDENCE: ")
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: UNFAMILIAR\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.1\nANSWER_CONFIDENCE: -")
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: nan\nANSWER_CONFIDENCE: 0.5")
    # malformed recognition + contradictory combos + duplicate/extra fields
    with pytest.raises(ValueError):
        make_response("known", "p", 0.9, 0.9)
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.9\nANSWER_CONFIDENCE: 0.5\nEXTRA: x")


def test_identity_exposure_separate_from_template_exposure_and_disjoint():
    groups = {
        I_KNOWN: ["e_x", "e_y"],
        I_TRAIN_UNKNOWN: ["u1"],
        I_EVAL_UNFAMILIAR: ["z9"],
        I_AMBIGUOUS_TRAIN: ["a1"],
        I_AMBIGUOUS_EVAL: ["a2"],
        I_CALIBRATION: ["c1"],
    }
    validate_identity_splits(groups)
    # known identity in training AND eval on unseen template is allowed; template axes separate
    validate_template_splits([TPL_TRAIN], [TPL_TEST])
    validate_context_splits([CTX_TRAIN], [CTX_TEST])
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
        validate_context_splits([CTX_TRAIN], [CTX_TRAIN])
    with pytest.raises(ValueError):
        validate_combination_splits([COMB_TRAIN], [COMB_TRAIN])
    with pytest.raises(ValueError):
        assert_disjoint("x", {"e"}, {"e"})


def test_no_answer_or_identity_leakage():
    train = [("ctx", SAME), ("a", "p")]
    assert_no_answer_leakage(train, [("other", DIFFERENT)])  # shared label SAME not 'leakage'
    with pytest.raises(ValueError):
        assert_no_answer_leakage(train, [("ctx", SAME)])  # memorized (context,answer) pair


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
    cal_known = ["c0", "c1"]
    with pytest.raises(ValueError):
        fit_calibrator(
            [CalibrationExample(0.5, 1, "c1", True, True)],
            kind="knownness",
            split="final_eval",
            calibration_identities=cal_known,
            training_identities=["e_x"],
            eval_identities=["z9"],
        )
    knownness_examples = [
        CalibrationExample(0.1, 0, "c0", False, True),
        CalibrationExample(0.9, 1, "c1", True, True),
        CalibrationExample(0.8, 1, "c1b", True, True),
        CalibrationExample(0.2, 0, "c0b", False, True),
    ]
    answer_examples = [CalibrationExample(0.9, 1, "ca", True, True), CalibrationExample(0.1, 0, "cb", True, True)]
    knownness = fit_calibrator(
        knownness_examples,
        kind="knownness",
        split=CALIBRATION_SPLIT,
        calibration_identities=["c0", "c1", "c1b", "c0b"],
        training_identities=["e_x"],
        eval_identities=["z9"],
    )
    answer = fit_calibrator(
        answer_examples,
        kind="answer",
        split=CALIBRATION_SPLIT,
        calibration_identities=["ca", "cb"],
        training_identities=["e_x"],
        eval_identities=["z9"],
    )
    assert knownness.kind == "knownness" and answer.kind == "answer" and knownness is not answer
    assert knownness.fitted_on == answer.fitted_on == CALIBRATION_SPLIT
    p = apply_calibrator(knownness, 0.95)
    assert 0.0 <= p <= 1.0
    metrics = calibration_metrics([(0.9, 1), (0.1, 0), (0.8, 1), (0.2, 0)])
    assert set(metrics) == {"brier", "ece", "n"} and metrics["n"] == 4.0
    assert CALIBRATION_SPLIT == "calibration"


def test_calibration_class_completeness_and_isolation():
    cal = ["c0", "c1"]
    base_known = dict(
        kind="knownness",
        split=CALIBRATION_SPLIT,
        calibration_identities=cal,
        training_identities=["e_x"],
        eval_identities=["z9"],
    )
    with pytest.raises(ValueError):  # knownness needs both known + unfamiliar
        fit_calibrator([CalibrationExample(0.9, 1, "c1", True, True)], **base_known)
    with pytest.raises(ValueError):  # knownness label/flag mismatch
        fit_calibrator(
            [CalibrationExample(0.9, 1, "c0", False, True), CalibrationExample(0.9, 1, "c1", True, True)], **base_known
        )
    answer_base = dict(
        kind="answer",
        split=CALIBRATION_SPLIT,
        calibration_identities=cal,
        training_identities=["e_x"],
        eval_identities=["z9"],
    )
    with pytest.raises(ValueError):  # answer needs correct + incorrect answered-known
        fit_calibrator([CalibrationExample(0.9, 1, "c0", True, True)], **answer_base)
    with pytest.raises(ValueError):  # not answered-known
        fit_calibrator(
            [CalibrationExample(0.9, 1, "c0", True, False), CalibrationExample(0.1, 0, "c1", True, True)], **answer_base
        )
    with pytest.raises(ValueError):  # answered-known requires known
        fit_calibrator(
            [CalibrationExample(0.9, 1, "c0", False, True), CalibrationExample(0.1, 0, "c1", True, True)], **answer_base
        )
    # calibration identity isolation NOT optional
    with pytest.raises(ValueError):
        fit_calibrator(
            [CalibrationExample(0.9, 1, "c1", True, True), CalibrationExample(0.1, 0, "c0", False, True)],
            kind="knownness",
            split=CALIBRATION_SPLIT,
            calibration_identities=["c0", "c1"],
            training_identities=["c0"],
            eval_identities=[],
        )
    with pytest.raises(ValueError):
        fit_calibrator(
            [CalibrationExample(0.9, 1, "z9", True, True), CalibrationExample(0.1, 0, "c0", False, True)],
            kind="knownness",
            split=CALIBRATION_SPLIT,
            calibration_identities=["z9", "c0"],
            training_identities=[],
            eval_identities=["z9"],
        )
    with pytest.raises(ValueError):  # example identity not in calibration split
        fit_calibrator(
            [CalibrationExample(0.9, 1, "e_x", True, True), CalibrationExample(0.1, 0, "c0", False, True)],
            kind="knownness",
            split=CALIBRATION_SPLIT,
            calibration_identities=["c0"],
            training_identities=["e_x"],
            eval_identities=[],
        )


def test_risk_coverage_and_calibration_metric_validation():
    pairs = [(0.9, 1), (0.1, 0), (0.8, 1), (0.2, 0)]
    rows = risk_coverage(pairs, thresholds=[0.0, 0.5, 1.0])
    assert [r["threshold"] for r in rows] == [0.0, 0.5, 1.0]
    assert rows[0]["coverage"] == 1.0 and rows[-1]["coverage"] == 0.0
    assert rows[1]["answered"] == 2.0 and rows[1]["selective_accuracy"] == 1.0 and rows[1]["selective_risk"] == 0.0
    assert math.isnan(rows[-1]["selective_accuracy"]) and math.isnan(rows[-1]["selective_risk"])
    assert "overall_risk" in rows[0]
    # default thresholds incl 0/1 + observed confidences
    assert risk_coverage(pairs)
    # Brier/ECE validated: confidence ranges, labels, bin counts, nonempty
    for bad in ([(1.2, 1)], [(0.5, 2)], [(0.5, True)], [(float("nan"), 1)], [(0.5, 1.0)], []):
        with pytest.raises(ValueError):
            calibration_metrics(bad)
    for nb in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            calibration_metrics(pairs, n_bins=nb)
    assert set(calibration_metrics(pairs)) == {"brier", "ece", "n"}
    with pytest.raises(ValueError):
        risk_coverage([(1.2, 1)])
    with pytest.raises(ValueError):
        risk_coverage([(0.5, 2)])
    with pytest.raises(ValueError):
        risk_coverage(pairs, thresholds=[1.5])


def test_replay_accounting_new_vs_replay_tokens_equal_total():
    total = 128
    train = ["train0", "train1"]
    ev = ["eval0"]
    a = replay_accounting(
        total, 0, condition="stable-adaptive", total_budget=total, training_examples=train, evaluation_examples=ev
    )
    assert a.replay_tokens == 0 and a.new_skill_tokens == total and a.total_tokens == total
    n_replay = int(total * REPLAY_FRACTION)
    r = replay_accounting(
        total,
        n_replay,
        condition=REPLAY_CONDITION,
        total_budget=total,
        replay_examples=["train0"] * n_replay,
        training_examples=train,
        evaluation_examples=ev,
    )
    assert r.replay_tokens == 19 and r.new_skill_tokens == total - 19 and r.total_tokens == total
    assert REPLAY_FRACTION == 0.15 and REPLAY_CONDITION == "shared-replay"
    with pytest.raises(ValueError):
        replay_accounting(total, 5, condition="shared", total_budget=total)  # only shared-replay
    with pytest.raises(ValueError):
        replay_accounting(
            total,
            5,
            condition=REPLAY_CONDITION,
            total_budget=total,
            replay_examples=["train0"] * 5,
            training_examples=train,
        )  # !=15%


def test_replay_integrity_types_ranges_totals_no_eval():
    total = 128
    n = int(total * REPLAY_FRACTION)
    train = ["train0", "train1"]
    replay = ["train0"] * n
    good = dict(
        condition=REPLAY_CONDITION,
        total_budget=total,
        replay_examples=replay,
        training_examples=train,
        evaluation_examples=["eval0"],
    )
    # replay examples must come from training; evaluation never enters replay
    with pytest.raises(ValueError):
        replay_accounting(
            total, n, replay_examples=["x"] * n, **{k: v for k, v in good.items() if k != "replay_examples"}
        )
    with pytest.raises(ValueError):
        replay_accounting(
            total, n, **{**good, "replay_examples": ["eval0"] + replay[1:], "evaluation_examples": ["eval0"]}
        )
    with pytest.raises(ValueError):
        replay_accounting(total, n, **{**good, "replay_examples": []})  # positive needs replay
    with pytest.raises(ValueError):
        replay_accounting(total, n, **{**good, "training_examples": []})  # no training
    # shared-replay nonzero budget must not have zero replay allocation
    with pytest.raises(ValueError):
        replay_accounting(total, 0, **{k: v for k, v in good.items() if k != "replay_examples"})
    # token types + ranges + equal total budgets
    for kwargs in (
        dict(total_tokens=total, replay_tokens=n, total_budget=total - 1),
        dict(total_tokens=total, replay_tokens=-1, total_budget=total),
        dict(total_tokens=total, replay_tokens=n + 1000, total_budget=total),
        dict(total_tokens=total, replay_tokens=float(n), total_budget=total),
        dict(total_tokens=total, replay_tokens=bool(n), total_budget=total),
        dict(total_tokens=total, replay_tokens=n, total_budget=float(total)),
        dict(total_tokens=True, replay_tokens=0, total_budget=1),
    ):
        with pytest.raises(ValueError):
            replay_accounting(
                kwargs["total_tokens"],
                kwargs["replay_tokens"],
                condition="stable-adaptive",
                total_budget=kwargs["total_budget"],
            )
    with pytest.raises(ValueError):
        replay_accounting(total, n, **{**good, "total_budget": total + 1})
    a = replay_accounting(total, 0, condition="stable-adaptive", total_budget=total)
    r = replay_accounting(total, n, **good)
    assert_equal_total_budgets([a, r], total)
    with pytest.raises(ValueError):
        assert_equal_total_budgets([a, r], total + 1)
    with pytest.raises(ValueError):
        assert_equal_total_budgets([ReplayAccounting(total, 0, 0)], total)  # new+replay!=total
    with pytest.raises(ValueError):
        assert_replay_integrity(["x"], ["t"], ["e"])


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
    assert n_needed > N_SEEDS  # n=5 typically underpowered
    k = alpha_adj_family(ALPHA, 4)
    assert k == ALPHA / 4  # multiple primary endpoints reduce per-test alpha
    power5 = paired_power(MIN_MEANINGFUL_EFFECT, sd, N_SEEDS, alpha_adj=k)
    assert 0.0 <= power5 <= 1.0
    adj = holm_adjust({"transfer": 0.01, "composition": 0.04, "retention": 0.03, "unknown": 0.20})
    assert adj["transfer"] <= adj["composition"] <= 1.0
    # p<0.05 not proof; classification rests on effect + uncertainty, NOT post-hoc achieved power
    pt = paired_t_result([x + 0.5 for x in d], adjusted_p_value=0.01, family_size=4, achieved_power=0.4)
    assert (
        classify_result(
            transfer_effect=0.12,
            composition_effect=0.12,
            retention_effect=0.0,
            acquisition_effect=0.0,
            mme=MIN_MEANINGFUL_EFFECT,
            paired_test=pt,
            no_worse_retention=True,
            non_inferior_acquisition=True,
            leakage_clear=True,
            negative_controls_flat=True,
            not_compute_only=True,
        )
        == "SUPPORTS-EXPLORATORY"
    )


def test_reviewer_fixes_nan_power_f1_calibration_isolation():
    # NaN achieved_power rejected; power is a diagnostic, NOT a classification gate
    pt = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, float("nan"), "paired_t+holm")
    with pytest.raises(ValueError):  # NaN power rejected; not silently classified
        classify_result(
            transfer_effect=0.5, composition_effect=0.5, retention_effect=0.0, acquisition_effect=0.0,
            mme=MIN_MEANINGFUL_EFFECT, paired_test=pt, no_worse_retention=True, non_inferior_acquisition=True,
            leakage_clear=True, negative_controls_flat=True, not_compute_only=True,
        )
    # f1_unfamiliar standard F1 with UNFAMILIAR positive; known->UNCERTAIN not 'fp_unfamiliar'
    recs = [
        RecognitionRecord(False, make_response(UNFAMILIAR, ABSTAIN, 0.1, None)),  # tp_u
        RecognitionRecord(True, make_response(KNOWN, "p", 0.9, 0.9)),  # ok known
        RecognitionRecord(True, make_response(UNFAMILIAR, ABSTAIN, 0.2, None)),  # fp_u (known->UNFAMILIAR)
    ]
    f1 = recognition_metrics(recs)["f1_unfamiliar"]
    assert f1 == pytest.approx(2 * (1 / 2) * 1 / ((1 / 2) + 1))
    # Holm validates p-values
    with pytest.raises(ValueError):
        holm_adjust({"x": float("nan")})
    with pytest.raises(ValueError):
        holm_adjust({"x": 1.5})


def test_classification_hardened_directed_stats_distinct_endpoints():
    base_pt = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, 0.9, "paired_t+holm", 0.11, 0.20)
    base = dict(
        transfer_effect=0.12,
        composition_effect=0.12,
        retention_effect=0.0,
        acquisition_effect=0.0,
        mme=MIN_MEANINGFUL_EFFECT,
        paired_test=base_pt,
        no_worse_retention=True,
        non_inferior_acquisition=True,
        leakage_clear=True,
        negative_controls_flat=True,
        not_compute_only=True,
    )
    assert classify_result(**base) == "SUPPORTS-EXPLORATORY"
    # transfer + composition + retention + acquisition NOT merged/lost
    assert classify_result(**{**base, "transfer_effect": 0.5, "composition_effect": 0.0}) != "SUPPORTS-EXPLORATORY"
    assert classify_result(**{**base, "composition_effect": 0.5, "transfer_effect": 0.0}) != "SUPPORTS-EXPLORATORY"
    assert classify_result(**{**base, "no_worse_retention": False}) != "SUPPORTS-EXPLORATORY"
    assert classify_result(**{**base, "non_inferior_acquisition": False}) != "SUPPORTS-EXPLORATORY"
    # reject NaN/infinite effect sizes + invalid MME
    for key in ("transfer_effect", "composition_effect", "retention_effect", "acquisition_effect"):
        for bad in (float("nan"), float("inf"), -1.0):
            with pytest.raises(ValueError):
                classify_result(**{**base, key: bad})
    for bad_mme in (float("nan"), float("inf"), 0.0, -0.1, 1.5, 0.01, True):
        with pytest.raises(ValueError):
            classify_result(**{**base, "mme": bad_mme})
    # no significance without correctly directed effect + real procedure; no bare boolean
    assert (
        classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.5, "positive", 5, True, True, 4, 0.9)})
        != "SUPPORTS-EXPLORATORY"
    )
    assert (
        classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.02, "none", 5, True, True, 4, 0.9)})
        != "SUPPORTS-EXPLORATORY"
    )
    # procedure name cannot be blank
    with pytest.raises(ValueError):
        classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, 0.9, "")})
    with pytest.raises(ValueError):
        classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.02, "positive", 1, True, True, 4, 0.9)})
    with pytest.raises(ValueError):
        classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.02, "positive", 5, False, True, 4, 0.9)})
    with pytest.raises(ValueError):
        classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.02, "positive", 5, True, False, 4, 0.9)})
    with pytest.raises(ValueError):
        classify_result(
            **{**base, "paired_test": PairedTestResult(float("nan"), 0.02, "positive", 5, True, True, 4, 0.9)}
        )
    with pytest.raises(ValueError):
        classify_result(**{**base, "paired_test": True})
    # negative correctly directed + adjusted -> FALSIFIES; achieved power NOT a gate
    neg = PairedTestResult(0.01, 0.02, "negative", 5, True, True, 4, 0.9, "paired_t+holm")
    assert classify_result(**{**base, "paired_test": neg}) == FALSIFIES
    assert classify_result(**{**base, "paired_test": PairedTestResult(0.01, 0.02, "negative", 5, True, True, 4, 0.1)}) == FALSIFIES
    # leakage + negative controls + compute-only
    assert classify_result(**{**base, "leakage_clear": False}) == FALSIFIES
    assert classify_result(**{**base, "negative_controls_flat": False}) == FALSIFIES
    assert classify_result(**{**base, "not_compute_only": False}) != "SUPPORTS-EXPLORATORY"
    # paired_t_result computes direction/p-value; adjusted p + Holm + family required
    pt = paired_t_result(
        [0.12, 0.11, 0.13, 0.10, 0.14], adjusted_p_value=0.02, family_size=4, achieved_power=0.9, holm_applied=True
    )
    assert pt.direction == "positive" and pt.paired and pt.holm_applied and pt.n == 5 and pt.p_value >= 0.0
    with pytest.raises(ValueError):
        paired_t_result([0.12], adjusted_p_value=0.02, family_size=4, achieved_power=0.9)
    with pytest.raises(ValueError):
        paired_t_result([0.12, float("nan")], adjusted_p_value=0.02, family_size=4, achieved_power=0.9)


def test_exploratory_not_confirmatory_and_skill_structure():
    assert EXPLORATORY == "exploratory"
    assert isinstance(SKILL_TASKS["S1"], SkillTask)
    assert set(SKILL_TASKS) == {"S1", "S2", "S3"}
    assert SKILL_TASKS["S1"].reusable_component.startswith("identity")
    assert SKILL_TASKS["S2"].reusable_component.startswith("context-independent")
    assert SKILL_TASKS["S3"].reusable_component.startswith("relation operator")


def test_achieved_power_not_a_gate_classification_uses_effect_and_uncertainty():
    # post-hoc achieved power must NOT determine classification; observed effect + uncertainty + prespecified criteria do.
    assert POWER == 0.80
    low_power = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, 0.50, "paired_t+holm", 0.11, 0.20)  # achieved_power < 0.80
    base = dict(transfer_effect=0.12, composition_effect=0.12, retention_effect=0.0, acquisition_effect=0.0,
                mme=MIN_MEANINGFUL_EFFECT, paired_test=low_power, no_worse_retention=True, non_inferior_acquisition=True,
                leakage_clear=True, negative_controls_flat=True, not_compute_only=True)
    # low achieved power + observed effect meets MME + adjusted-significant + prespecified criteria -> SUPPORTS-EXPLORATORY (not UNDERPOWERED)
    assert classify_result(**base) == "SUPPORTS-EXPLORATORY"
    # low achieved power does NOT rescue a nonsignificant result; nonsignificant != no effect
    nonsig = PairedTestResult(0.01, 0.50, "positive", 5, True, True, 4, 0.50, "paired_t+holm")
    assert classify_result(**{**base, "paired_test": nonsig}) == UNDERPOWERED
    assert classify_result(**{**base, "paired_test": nonsig}) != "SUPPORTS-EXPLORATORY"
    # high achieved power does NOT rescue a weak observed effect
    high_power = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, 1.0, "paired_t+holm")
    assert classify_result(**{**base, "composition_effect": 0.0, "paired_test": high_power}) != "SUPPORTS-EXPLORATORY"
    # achieved power below 0.80 + correctly directed adjusted negative effect -> FALSIFIES (effect/uncertainty, not power)
    neg = PairedTestResult(0.01, 0.02, "negative", 5, True, True, 4, 0.30, "paired_t+holm")
    assert classify_result(**{**base, "paired_test": neg}) == FALSIFIES
    # leakage/failed negative controls dominate regardless of achieved power
    assert classify_result(**{**base, "leakage_clear": False}) == FALSIFIES
    # power remains available as clearly-labelled descriptive/planning diagnostic, NOT a classification gate
    sd = 0.1
    assert paired_power(MIN_MEANINGFUL_EFFECT, sd, N_SEEDS, alpha_adj=alpha_adj_family(ALPHA, 4)) < POWER
    assert required_paired_n(MIN_MEANINGFUL_EFFECT, sd, alpha_adj=alpha_adj_family(ALPHA, 4)) > 0.0
    assert classify_result(**base) == "SUPPORTS-EXPLORATORY"  # still classified without any powered>=POWER check


def test_confidence_interval_vs_mme_four_way_classification():
    mme = MIN_MEANINGFUL_EFFECT  # 0.10
    base = dict(transfer_effect=0.12, composition_effect=0.12, retention_effect=0.0, acquisition_effect=0.0, mme=mme,
                no_worse_retention=True, non_inferior_acquisition=True, leakage_clear=True, negative_controls_flat=True, not_compute_only=True)
    # 1. positive significant effect satisfying MME -> SUPPORTS-EXPLORATORY
    pos = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, 0.5, "paired_t+holm", 0.11, 0.20)
    assert classify_result(**base, paired_test=pos) == "SUPPORTS-EXPLORATORY"
    # 2. nonsignificant result whose interval still includes MME -> UNDERPOWERED-INCONCLUSIVE (NOT no effect)
    nonsig_incl_mme = PairedTestResult(0.30, 0.50, "positive", 5, True, True, 4, 0.5, "paired_t+holm", 0.02, 0.20)
    assert classify_result(**base, paired_test=nonsig_incl_mme) == UNDERPOWERED
    assert classify_result(**base, paired_test=nonsig_incl_mme) != "WEAKENS"
    assert classify_result(**base, paired_test=nonsig_incl_mme) != "FALSIFIES"
    # 3. interval that rules out the MME (hi < mme) -> WEAKENS; nonsignificant p alone is not no effect
    rules_out = PairedTestResult(0.30, 0.50, "positive", 5, True, True, 4, 0.5, "paired_t+holm", 0.0, 0.05)
    assert classify_result(**base, paired_test=rules_out) == WEAKENS
    # 4. meaningful negative effect -> appropriate negative classification (correctly directed + adjusted)
    negative = PairedTestResult(0.01, 0.02, "negative", 5, True, True, 4, 0.5, "paired_t+holm", -0.20, -0.11)
    assert classify_result(**base, paired_test=negative) == FALSIFIES
    # achieved power < 0.80 does not itself trigger UNDERPOWERED when effect + uncertainty criteria hold
    low_power_pos = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 4, 0.3, "paired_t+holm", 0.11, 0.20)
    assert classify_result(**base, paired_test=low_power_pos) == "SUPPORTS-EXPLORATORY"



def _mme_base(mme=MIN_MEANINGFUL_EFFECT):
    return dict(transfer_effect=0.12, composition_effect=0.12, retention_effect=0.0, acquisition_effect=0.0, mme=mme,
                no_worse_retention=True, non_inferior_acquisition=True, leakage_clear=True, negative_controls_flat=True, not_compute_only=True)


def test_significant_vs_zero_but_not_above_mme_is_underpowered():
    mme = MIN_MEANINGFUL_EFFECT  # 0.10
    # adjusted-significant positive vs ZERO + scalar point >= MME, BUT adjusted interval not demonstrably ABOVE MME
    pt = PairedTestResult(0.001, 0.01, "positive", 5, True, True, 4, 0.9, "paired_t_normal_approx+holm", mme - 0.02, mme + 0.10)
    assert pt.adjusted_p_value <= ALPHA and pt.direction == "positive"  # significant vs zero
    assert pt.ci_low <= mme < pt.ci_high  # interval still includes MME -> not demonstrably above MME
    out = classify_result(**_mme_base(mme), paired_test=pt)
    assert out == UNDERPOWERED and out != "SUPPORTS-EXPLORATORY" and out != WEAKENS and out != FALSIFIES


def test_adjusted_lower_bound_above_mme_supports_if_all_other_criteria_pass():
    mme = MIN_MEANINGFUL_EFFECT
    pt = PairedTestResult(0.001, 0.01, "positive", 5, True, True, 4, 0.9, "paired_t_normal_approx+holm", mme + 0.01, mme + 0.10)
    assert pt.ci_low > mme
    assert classify_result(**_mme_base(mme), paired_test=pt) == "SUPPORTS-EXPLORATORY"
    # ...and every prespecified non-statistical criterion still required
    assert classify_result(**{**_mme_base(mme), "paired_test": pt, "no_worse_retention": False}) != "SUPPORTS-EXPLORATORY"
    assert classify_result(**{**_mme_base(mme), "paired_test": pt, "non_inferior_acquisition": False}) != "SUPPORTS-EXPLORATORY"
    assert classify_result(**{**_mme_base(mme), "paired_test": pt, "not_compute_only": False}) != "SUPPORTS-EXPLORATORY"


def test_adjusted_upper_bound_below_mme_weakens():
    mme = MIN_MEANINGFUL_EFFECT
    pt = PairedTestResult(0.30, 0.50, "positive", 5, True, True, 4, 0.9, "paired_t_normal_approx+holm", 0.0, mme - 0.01)
    assert pt.ci_high < mme and pt.adjusted_p_value > ALPHA  # rules out MME; nonsignificant vs zero is NOT 'no effect'
    assert classify_result(**_mme_base(mme), paired_test=pt) == WEAKENS


def test_multiplicity_adjustment_changes_otherwise_significant_mme_decision():
    mme = MIN_MEANINGFUL_EFFECT
    diffs = [0.11, 0.19, 0.11, 0.19, 0.15]
    base = _mme_base(mme)
    base.update(transfer_effect=0.15, composition_effect=0.15)
    # same paired data + same significant adjusted p; ONLY Holm family size differs -> adjusted interval width differs
    small = paired_t_result(diffs, adjusted_p_value=0.01, family_size=8, achieved_power=0.9)
    large = paired_t_result(diffs, adjusted_p_value=0.01, family_size=16, achieved_power=0.9)
    assert small.adjusted_p_value == large.adjusted_p_value <= ALPHA
    assert small.family_size == 8 and large.family_size == 16
    assert small.ci_low > mme and large.ci_low <= mme  # multiplicity-adjusted lower bound crosses MME
    assert classify_result(**base, paired_test=small) == "SUPPORTS-EXPLORATORY"
    assert classify_result(**base, paired_test=large) == UNDERPOWERED


def test_transfer_and_composition_applied_independently_one_uncertain_blocks_support():
    mme = MIN_MEANINGFUL_EFFECT
    transfer_pt = PairedTestResult(0.001, 0.01, "positive", 5, True, True, 2, 0.9, "paired_t_normal_approx+holm", mme + 0.01, mme + 0.10)
    # composition endpoint INDEPENDENTLY remains uncertain around MME -> not concealed by strong transfer
    composition_pt = PairedTestResult(0.01, 0.02, "positive", 5, True, True, 2, 0.9, "paired_t_normal_approx+holm", mme - 0.02, mme + 0.10)
    base = _mme_base(mme)
    base.update(paired_test=transfer_pt)
    assert classify_result(**base) == "SUPPORTS-EXPLORATORY"  # shared test for both endpoints + scalars
    out = classify_result(**base, composition_test=composition_pt)
    assert out == UNDERPOWERED and out != "SUPPORTS-EXPLORATORY"  # one endpoint meeting MME, other uncertain
    # symmetric: transfer uncertain while composition meets MME
    out2 = classify_result(**base, transfer_test=composition_pt, composition_test=transfer_pt)
    assert out2 == UNDERPOWERED and out2 != "SUPPORTS-EXPLORATORY"
    # per-endpoint family_size/multiplicity validated independently
    with pytest.raises(ValueError):
        classify_result(**base, composition_test=PairedTestResult(0.01, 0.02, "positive", 5, True, False, 2, 0.9, "x", mme + 0.01, mme + 0.10))
