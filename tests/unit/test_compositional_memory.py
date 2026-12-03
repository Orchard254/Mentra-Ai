"""Dataset-free tests for the reviewed sequential compositional-learning harness."""

from __future__ import annotations

import math

import pytest

from mentra.memory.guardrails import GuardrailEvidence, GuardrailFamily, paired_guardrail_family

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
    PRIMARY_LEFT,
    PRIMARY_RIGHT,
    REHEARSAL_BENCHMARK,
    FULL_MODEL_REFERENCE,
    PairedEndpointEvidence,
    PairedPrimaryFamily,
    PRIMARY_ENDPOINTS,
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
    paired_power,
    paired_primary_family,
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


_SEEDS = (11, 23, 37, 41, 59)


def _seed_map(values):
    return dict(zip(_SEEDS, values))


def _primary_family(transfer, composition):
    return paired_primary_family(
        {
            "transfer": _seed_map(transfer),
            "composition": _seed_map(composition),
        }
    )


def _guardrail_family(retention=None, acquisition=None):
    retention = retention or [-0.03, -0.02, -0.04, -0.01, -0.03]
    acquisition = acquisition or [-0.02, -0.01, -0.03, -0.02, -0.01]
    return paired_guardrail_family({"retention": _seed_map(retention), "acquisition": _seed_map(acquisition)})


def _classification_args(family, guardrails=None):
    return dict(
        primary_family=family,
        guardrail_family=guardrails or _guardrail_family(),
        mme=MIN_MEANINGFUL_EFFECT,
        leakage_clear=True,
        negative_controls_flat=True,
        not_compute_only=True,
    )


def _strong_primary_family():
    return _primary_family(
        [0.18, 0.19, 0.20, 0.21, 0.22],
        [0.17, 0.19, 0.21, 0.20, 0.23],
    )


def test_fixed_co_primary_family_computes_holm_and_simultaneous_intervals():
    family = _strong_primary_family()
    assert family.endpoint_names == PRIMARY_ENDPOINTS == ("transfer", "composition")
    assert len(family.endpoint_results) == 2
    rows = dict(family.endpoint_results)
    expected = holm_adjust({name: rows[name].p_value for name in PRIMARY_ENDPOINTS})

    for name in PRIMARY_ENDPOINTS:
        result = rows[name]
        assert result.seed_ids == _SEEDS
        assert len(result.differences) == N_SEEDS == 5
        assert result.adjusted_p_value == pytest.approx(expected[name])
        assert result.mean_effect == pytest.approx(sum(result.differences) / N_SEEDS)
        assert result.ci_low < result.mean_effect < result.ci_high

    assert alpha_adj_family(ALPHA, len(PRIMARY_ENDPOINTS)) == ALPHA / 2
    assert comparison_hierarchy()["co_primary_family_size"] == 2


def test_co_primary_family_rejects_missing_extra_mismatched_seed_sets_and_wrong_count():
    with pytest.raises(ValueError, match="exactly"):
        paired_primary_family({"transfer": _seed_map([0.1] * 5)})

    with pytest.raises(ValueError, match="exactly"):
        paired_primary_family(
            {
                "transfer": _seed_map([0.1] * 5),
                "composition": _seed_map([0.1] * 5),
                "retention": _seed_map([0.1] * 5),
            }
        )

    mismatched = _seed_map([0.1] * 5)
    mismatched[61] = mismatched.pop(59)
    with pytest.raises(ValueError, match="same five"):
        paired_primary_family(
            {
                "transfer": _seed_map([0.1] * 5),
                "composition": mismatched,
            }
        )

    with pytest.raises(ValueError, match="same five"):
        paired_primary_family(
            {
                "transfer": _seed_map([0.1] * 4),
                "composition": _seed_map([0.1] * 5),
            }
        )

    bad = _seed_map([0.1] * 5)
    bad[11] = math.nan
    with pytest.raises(ValueError, match="finite"):
        paired_primary_family(
            {
                "transfer": bad,
                "composition": _seed_map([0.1] * 5),
            }
        )

    with pytest.raises(ValueError):
        holm_adjust({})


def test_retention_and_acquisition_guardrails_are_derived_from_paired_loss_deltas():
    family = _strong_primary_family()
    assert classify_result(**_classification_args(family)) == "SUPPORTS-EXPLORATORY"
    retention_worse = _guardrail_family(retention=[0.06, 0.07, 0.05, 0.08, 0.06])
    assert classify_result(**_classification_args(family, retention_worse)) == WEAKENS
    acquisition_uncertain = _guardrail_family(acquisition=[-0.01, 0.01, 0.03, -0.02, 0.02])
    assert classify_result(**_classification_args(family, acquisition_uncertain)) == UNDERPOWERED


def test_guardrail_family_rejects_mismatched_seeds_and_fabricated_intervals():
    family = _guardrail_family()
    rows = dict(family.endpoint_results)
    original = rows["retention"]
    forged = GuardrailEvidence(original.seed_ids, original.differences, original.mean_difference,
                               original.mean_difference - 0.001, original.mean_difference + 0.001)
    forged_family = GuardrailFamily(family.endpoint_names, (("retention", forged), ("acquisition", rows["acquisition"])))
    with pytest.raises(ValueError, match="recomputation"):
        classify_result(**_classification_args(_strong_primary_family(), forged_family))
    mismatched = _seed_map([-0.02] * 5)
    mismatched[61] = mismatched.pop(59)
    with pytest.raises(ValueError, match="same five"):
        paired_guardrail_family({"retention": _seed_map([-0.02] * 5), "acquisition": mismatched})


def test_classifier_recomputes_family_and_rejects_fabricated_adjustments_or_intervals():
    family = _strong_primary_family()
    rows = dict(family.endpoint_results)
    original = rows["transfer"]
    forged = PairedEndpointEvidence(
        original.seed_ids,
        original.differences,
        original.mean_effect,
        original.p_value,
        0.80,
        original.direction,
        original.ci_low,
        original.ci_high,
    )
    forged_family = PairedPrimaryFamily(
        family.endpoint_names,
        (("transfer", forged), ("composition", rows["composition"])),
    )
    with pytest.raises(ValueError, match="recomputation"):
        classify_result(**_classification_args(forged_family))

    forged_ci = PairedEndpointEvidence(
        original.seed_ids,
        original.differences,
        original.mean_effect,
        original.p_value,
        original.adjusted_p_value,
        original.direction,
        original.mean_effect - 0.001,
        original.mean_effect + 0.001,
    )
    bad_ci = PairedPrimaryFamily(
        family.endpoint_names,
        (("transfer", forged_ci), ("composition", rows["composition"])),
    )
    with pytest.raises(ValueError, match="recomputation"):
        classify_result(**_classification_args(bad_ci))

    incomplete = PairedPrimaryFamily(("transfer",), (("transfer", original),))
    with pytest.raises(ValueError, match="complete"):
        classify_result(**_classification_args(incomplete))


def test_both_co_primary_endpoints_must_exceed_mme_and_guardrails_must_pass():
    family = _strong_primary_family()
    assert classify_result(**_classification_args(family)) == "SUPPORTS-EXPLORATORY"

    args = _classification_args(family)
    args["not_compute_only"] = False
    assert classify_result(**args) != "SUPPORTS-EXPLORATORY"

    # Retention/acquisition decisions come from paired evidence, not pass booleans.
    failed_guardrails = _guardrail_family(retention=[0.06, 0.07, 0.05, 0.08, 0.06])
    assert classify_result(**_classification_args(family, failed_guardrails)) == WEAKENS

    args = _classification_args(family)
    args["leakage_clear"] = False
    assert classify_result(**args) == FALSIFIES

    args = _classification_args(family)
    args["negative_controls_flat"] = False
    assert classify_result(**args) == FALSIFIES


def test_significant_positive_but_uncertain_against_mme_is_inconclusive():
    family = _primary_family(
        [0.02, 0.18, 0.11, 0.09, 0.10],
        [0.17, 0.19, 0.21, 0.20, 0.23],
    )
    transfer = dict(family.endpoint_results)["transfer"]
    assert transfer.adjusted_p_value <= ALPHA
    assert transfer.ci_low <= MIN_MEANINGFUL_EFFECT < transfer.ci_high
    assert classify_result(**_classification_args(family)) == UNDERPOWERED


def test_interval_that_rules_out_mme_weakens_even_if_effect_is_positive():
    family = _primary_family(
        [0.01, 0.02, 0.03, 0.04, 0.05],
        [0.17, 0.19, 0.21, 0.20, 0.23],
    )
    assert dict(family.endpoint_results)["transfer"].ci_high < MIN_MEANINGFUL_EFFECT
    assert classify_result(**_classification_args(family)) == WEAKENS


def test_significant_negative_composition_endpoint_is_not_hidden_by_transfer():
    family = _primary_family(
        [0.17, 0.19, 0.21, 0.20, 0.23],
        [-0.22, -0.20, -0.21, -0.19, -0.18],
    )
    assert classify_result(**_classification_args(family)) == FALSIFIES


def test_paired_planning_diagnostics_and_absolute_mme_remain_distinct():
    assert MIN_MEANINGFUL_EFFECT == 0.10
    assert N_SEEDS == 5
    assert ALPHA == 0.05
    diffs = [0.30, -0.10, 0.25, 0.05, 0.15]
    var = paired_variance(diffs)
    sd = math.sqrt(var)
    assert var == pytest.approx(sum((x - sum(diffs) / 5) ** 2 for x in diffs) / 4)
    assert d_z(diffs) == pytest.approx((sum(diffs) / 5) / sd)
    assert MIN_MEANINGFUL_EFFECT != d_z(diffs)
    assert required_paired_n(
        MIN_MEANINGFUL_EFFECT,
        sd,
        alpha_adj=alpha_adj_family(ALPHA, 2),
    ) > N_SEEDS
    power5 = paired_power(
        MIN_MEANINGFUL_EFFECT,
        sd,
        N_SEEDS,
        alpha_adj=alpha_adj_family(ALPHA, 2),
    )
    assert 0.0 <= power5 <= 1.0
    adjusted = holm_adjust(
        {
            "transfer": 0.01,
            "composition": 0.04,
            "retention": 0.03,
            "unknown": 0.20,
        }
    )
    assert adjusted["transfer"] <= adjusted["composition"] <= 1.0


def test_unfamiliar_f1_and_invalid_holm_inputs():
    records = [
        RecognitionRecord(False, make_response(UNFAMILIAR, ABSTAIN, 0.1, None)),
        RecognitionRecord(True, make_response(KNOWN, "p", 0.9, 0.9)),
        RecognitionRecord(True, make_response(UNFAMILIAR, ABSTAIN, 0.2, None)),
    ]
    assert recognition_metrics(records)["f1_unfamiliar"] == pytest.approx(
        2 * (1 / 2) * 1 / ((1 / 2) + 1)
    )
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
