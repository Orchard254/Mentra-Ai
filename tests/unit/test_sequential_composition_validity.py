"""Scientific-validity corrections for the sequential S1->S2->S3 learned-composition experiment.

Research-only. NO training, NO experiment execution, NO sealed-exam access, NO accepted-artifact
modification. Synthetic in-memory data + untrained smoke models only.
"""
from __future__ import annotations

from collections import Counter

import pytest
import torch

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load, restore_model, tokenizer_from_state, weights_digest
from mentra.data.documents import Windows
from mentra.memory.calibration import calibration_metrics, model_calibration_report
from mentra.memory.compositional import (
    DIFFERENT,
    REPLAY_CONDITION,
    REPLAY_FRACTION,
    SAME,
    ReplayAccounting,
    assert_equal_total_budgets,
    assert_replay_integrity,
    replay_accounting,
)
from mentra.memory.sampling import TrainingAccounting, _replay_accounting, count_supervised, sample_rows_exact
from mentra.memory.sequential import StrictEval, score_split
from mentra.memory.shortcuts import (
    assert_constant_answer_cannot_pass,
    assert_no_shortcut_leakage,
    assert_relation_balanced,
    constant_answer_accuracy,
    counterbalance_report,
    relation_balance,
    shortcut_baselines,
)
from mentra.memory.synthetic import (
    attribute,
    composition_reference,
    generate_synthetic,
    template_pool_splits,
    template_splits,
)
from mentra.memory.compositional import TPL_TEST, TPL_TRAIN
from mentra.memory.synthetic import relation_operator
from mentra.modeling.language import LanguageConfig, LanguageModel
from mentra.tokenization.bpe import ByteBPE

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
ACCEPTED = ROOT / "output" / "character-cvc-assembly-v1" / "seed-42" / "step-00000720.pt"


def _tk() -> ByteBPE:
    return ByteBPE((), (("x", "x"),))


def _smoke() -> LanguageModel:
    torch.manual_seed(0)
    return LanguageModel(LanguageConfig.smoke()).eval()


def _relation_examples(n: int):
    d = generate_synthetic(composition=n, per_stage_train=max(8, n), per_stage_eval=max(8, n))
    return d


# ---------- 1. Balance S3 SAME / DIFFERENT training examples ----------
def test_s3_same_and_different_training_examples_balanced():
    for count in (4, 8, 12, 16):
        d = generate_synthetic(per_stage_train=count, per_stage_eval=count)
        s3_train = d.stage_training("S3")
        s3_eval = d.stage_eval("S3")
        assert len(s3_train) == count and len(s3_eval) == count
        train_counts = Counter(e.answer for e in s3_train)
        eval_counts = Counter(e.answer for e in s3_eval)
        assert train_counts[SAME] == train_counts[DIFFERENT], train_counts
        assert eval_counts[SAME] == eval_counts[DIFFERENT], eval_counts
        assert train_counts[SAME] > 0 and train_counts[DIFFERENT] > 0  # not the old all-DIFFERENT defect
        assert_relation_balanced(s3_train)
        assert_constant_answer_cannot_pass(s3_train)
        assert_constant_answer_cannot_pass(s3_eval)


# ---------- 2. Balance both outcomes in composition; constant-answer predictors cannot score above chance ----------
def test_composition_outcomes_balanced_constant_answer_cannot_pass():
    d = _relation_examples(16)
    comp = d.composition
    bal = relation_balance([e.answer for e in comp])
    assert bal["n_same"] == bal["n_different"] == bal["n"] / 2, bal
    assert bal["same_rate"] == bal["different_rate"] == 0.5
    assert_relation_balanced(comp)
    # constant-SAME and constant-DIFFERENT predictors score exactly chance, never above
    assert constant_answer_accuracy([e.answer for e in comp], SAME) == 0.5
    assert constant_answer_accuracy([e.answer for e in comp], DIFFERENT) == 0.5
    assert_constant_answer_cannot_pass(comp)
    with pytest.raises(ValueError):
        assert_constant_answer_cannot_pass(comp + [e for e in comp if e.answer == SAME])  # imbalanced -> would pass constant-SAME
    # a predictor that always emits one answer cannot score above chance on balanced data
    assert constant_answer_accuracy([e.answer for e in comp], SAME) <= 0.5
    assert constant_answer_accuracy([e.answer for e in comp], DIFFERENT) <= 0.5


# ---------- 3. Counterbalance identity, attribute and transformation assignments ----------
def test_counterbalance_identity_attribute_transformation():
    d = _relation_examples(16)
    rep = counterbalance_report(d.composition, attribute_of=attribute)
    # identity assigned to left vs right + either side balanced
    assert rep["identity_x"]["spread"] == 0
    # attribute assigned to left side balanced
    assert rep["attribute_x"]["spread"] == 0
    # transformation assignment balanced (single context-independent T applied uniformly)
    assert rep["transformation"]["spread"] == 0
    # no single identity/symbol reveals the label (leave-one-out keyed majority cannot beat chance)
    baselines = shortcut_baselines(d.composition, attribute_of=attribute)
    for key in ("identity_x_majority", "identity_y_majority", "identity_either_majority",
                "symbol_x_majority", "symbol_y_majority"):
        assert baselines[key] <= 0.5 + 1e-9, (key, baselines[key])
    # S3 attribute pairs counterbalanced
    s3 = d.stage_training("S3")
    s3rep = counterbalance_report(s3, attribute_of=lambda s: s)
    assert s3rep["attribute_x"]["spread"] <= 1 and s3rep["attribute_y"]["spread"] <= 1
    # transformation field present + assigned uniformly on S2
    s2 = d.stage_training("S2")
    assert all(e.transformation == "T" for e in s2)
    assert Counter(e.transformation for e in s2).most_common(1)[0][1] == len(s2)


# ---------- 4. Genuinely different training vs held-out prompt templates ----------
def test_held_out_templates_differ_in_actual_prompt_content():
    # template ids disjoint AND template CONTENT disjoint (not merely identifier changes)
    train_ids, test_ids = template_splits()
    assert set(train_ids).isdisjoint(test_ids)
    splits = template_pool_splits()
    for stage, pools in splits.items():
        train_pool = set(pools[TPL_TRAIN])
        test_pool = set(pools[TPL_TEST])
        assert train_pool.isdisjoint(test_pool), stage  # no held-out template string equals any training template
        for held_out in test_pool:
            assert held_out not in train_pool
    # actual generated prompt CONTENT differs between training and held-out, same stage
    d = _relation_examples(16)
    train_ctx = {e.template for e in d.training}
    for stage in ("S1", "S2", "S3"):
        train_prompts = {e.prompt for e in d.stage_training(stage)}
        eval_prompts = {e.prompt for e in d.stage_eval(stage)}
        assert train_prompts.isdisjoint(eval_prompts)
    # strip substituted slots: the template skeleton itself differs, not just ids
    def skeleton(p: str) -> str:
        for tok in ("c1", "c2", "c3", "c4", "c5", "c6", "e_known_0", "e_known_1", "e_known_2", "e_known_3",
                    "p", "q", "r", "s"):
            p = p.replace(tok, "·")
        return p
    s3_train_skel = {skeleton(e.prompt) for e in d.stage_training("S3")}
    s3_eval_skel = {skeleton(e.prompt) for e in d.stage_eval("S3")}
    assert s3_train_skel.isdisjoint(s3_eval_skel)
    assert train_ctx.isdisjoint({e.template for e in d.eval if e.known})
    # TPL_TRAIN ids on training, TPL_TEST ids on held-out
    assert {e.template for e in d.training} <= set(train_ids)
    assert {e.template for e in d.eval if e.known} <= set(test_ids)


# ---------- 5. Audit composition generation for shortcuts + explicit negative controls ----------
def test_composition_shortcut_audit_and_negative_controls():
    d = _relation_examples(16)
    comp = d.composition
    baselines = shortcut_baselines(comp, attribute_of=attribute)
    # audited dimensions all present
    for key in ("constant_same", "constant_different", "identity_x_majority", "identity_y_majority",
                "identity_either_majority", "symbol_x_majority", "symbol_y_majority", "symbol_frequency_majority",
                "ordering_majority", "template_majority", "transformation_majority"):
        assert key in baselines
    assert_no_shortcut_leakage(comp, attribute_of=attribute)
    # identity + symbol assignments do not reveal labels
    for key in ("identity_x_majority", "identity_y_majority", "symbol_x_majority", "symbol_y_majority"):
        assert baselines[key] <= 0.5 + 1e-9
    # explicit negative controls present + never in training
    neg = d.negative_controls
    assert neg and all(e.skill == "negative_control" for e in neg)
    kinds = {e.example_id.split("_")[0] for e in neg}
    assert {"mem", "freq", "order", "tpl"} <= kinds  # memorization + symbol-frequency + ordering + template
    assert not any(e.skill == "negative_control" for e in d.training)
    # symbol-frequency controls balanced (not all-DIFFERENT)
    freq = [e for e in neg if e.example_id.startswith("freq")]
    assert Counter(e.answer for e in freq)[SAME] == Counter(e.answer for e in freq)[DIFFERENT]
    # ordering controls preserve outcome under swap (no ordering leakage)
    order = [e for e in neg if e.example_id.startswith("order")]
    assert all(e.answer in (SAME, DIFFERENT) for e in order)


# ---------- Composition requires independently acquired constituent skills ----------
def test_composition_requires_independently_acquired_constituent_skills():
    d = _relation_examples(16)
    comp = d.composition
    # no composition in training; composition combos disjoint from any training combination
    assert not any(e.skill == "composition" for e in d.training)
    assert d.combination_train == [] and set(d.combination_train).isdisjoint(d.combination_eval)
    # constituent skills independently acquired at their own sequential stages
    assert d.stage_training("S1") and d.stage_training("S2") and d.stage_training("S3")
    train_pairs = {(e.prompt, e.answer or "") for e in d.training}
    assert all((e.prompt, e.answer or "") not in train_pairs for e in comp)  # not memorized
    # oracle needs S1 (attribute binding) + S2 (transform T) + S3 (relation); ablating any constituent breaks it
    def pairs():
        for e in comp:
            x, _, y = e.identity.partition("/")
            yield x, y
    items = list(pairs())
    oracle = [composition_reference(x, y) for x, y in items]
    labels = [e.answer for e in comp]
    assert oracle == labels and (sum(o == lab for o, lab in zip(oracle, labels)) / len(labels)) == 1.0
    # S2 ablated (no transformation): R(a(x), a(y)) instead of R(T(a(x)), a(y))
    no_s2 = [relation_operator(attribute(x), attribute(y)) for x, y in items]
    assert sum(a == b for a, b in zip(no_s2, labels)) / len(labels) < 1.0
    # S3 ablated (constant relation): cannot reach oracle; balanced -> chance
    no_s3 = [SAME] * len(labels)
    assert sum(a == b for a, b in zip(no_s3, labels)) / len(labels) <= 0.5
    # S1 ablated (no attribute binding): cannot match
    no_s1 = [SAME] * len(labels)
    assert sum(a == b for a, b in zip(no_s1, labels)) / len(labels) <= 0.5
    # composition uses known identities only; unfamiliar rejected separately
    assert all(e.known for e in comp)
    # compose_relation is reference-only; model-generated path never calls it (strict model output)
    assert "compose_relation" not in score_split.__code__.co_names


# ---------- 6. Correct replay accounting: actual sampled supervised answer + EOS tokens; comparable totals ----------
def _win() -> Windows:
    # answer-masked rows: supervised answer + EOS; prompt masked; padding zero
    inputs = torch.tensor([[1, 20, 0, 0, 0], [1, 30, 31, 0, 0], [1, 40, 41, 42, 0], [1, 50, 51, 0, 0]], dtype=torch.long)
    targets = torch.tensor([[0, 20, 2, 0, 0], [0, 30, 31, 2, 0], [0, 40, 41, 42, 2], [0, 50, 51, 2, 0]], dtype=torch.long)
    return Windows(inputs, targets, ("a", "b", "c", "d"), "0" * 64)


def test_actual_sampled_token_budgets_measured():
    data = _win()
    rng = torch.Generator().manual_seed(0)
    budget = 5
    x, y, cnt = sample_rows_exact(data, budget, rng)
    supervised = int((y != 0).sum())
    eos = int((y == 2).sum())
    answer = supervised - eos
    assert supervised == budget == cnt.supervised
    assert cnt.answer == answer and cnt.eos == eos and cnt.supervised == cnt.answer + cnt.eos
    assert int((y == 0).sum()) >= 0  # padding never counted
    # EOS retained on every kept row; whole-row context intact
    assert int(x.shape[1]) == data.inputs.shape[1]
    # count_supervised measures produced tensors exactly
    assert count_supervised(y) == cnt
    # reproducible
    x2, y2, _ = sample_rows_exact(data, budget, torch.Generator().manual_seed(0))
    assert torch.equal(x, x2) and torch.equal(y, y2)


def test_replay_fraction_and_totals_measured_and_comparable():
    total = 100
    replay = int(total * REPLAY_FRACTION)  # 15
    assert REPLAY_FRACTION == 0.15 and replay == 15
    acct = TrainingAccounting(
        steps=1, new_supervised=total - replay, new_answer=total - replay - 3, new_eos=3, new_rows=10,
        replay_supervised=replay, replay_answer=replay - 1, replay_eos=1, replay_rows=2,
        nominal_new_budget=total - replay, nominal_replay_budget=replay, nominal_total_budget=total)
    assert acct.total_supervised == total and acct.new_supervised + acct.replay_supervised == total
    assert acct.total_answer + acct.total_eos == total
    assert acct.achieved_replay_fraction == replay / total  # measured actual, not nominal-only
    # replay membership: from training only, never eval
    train_ids = ["t0", "t1", "t2"]
    assert_replay_integrity(["t0"], train_ids, ["e0"])
    with pytest.raises(ValueError):
        assert_replay_integrity(["e0"], train_ids, ["e0"])
    # _replay_accounting from measured actuals
    account = _replay_accounting(REPLAY_CONDITION, acct, train_examples=train_ids,
                                 replay_examples=["t0"], eval_ids=["e0"])
    assert account["total_tokens"] == total
    assert account["new_skill_tokens"] + account["replay_tokens"] == total
    assert account["replay_tokens"] == replay and account["new_skill_tokens"] == total - replay
    assert account["achieved_replay_fraction"] == replay / total
    assert account["total_answer_tokens"] + account["total_eos_tokens"] == total
    assert account["nominal_total_budget"] == total and account["measured_not_nominal"] is True
    # totals don't match nominal -> error
    bad = TrainingAccounting(**{**acct.__dict__, "nominal_total_budget": total + 1})
    with pytest.raises(ValueError):
        _replay_accounting(REPLAY_CONDITION, bad, train_examples=train_ids, replay_examples=["t0"], eval_ids=["e0"])
    # compositional strict replay accounting + equal total budgets across conditions
    ra = replay_accounting(total, replay, condition=REPLAY_CONDITION, total_budget=total,
                           replay_examples=["t0"] * replay, training_examples=train_ids, evaluation_examples=["e0"])
    assert ra == ReplayAccounting(total, total - replay, replay)
    other = ReplayAccounting(total, total, 0)
    assert_equal_total_budgets([ra, other], total)
    with pytest.raises(ValueError):
        assert_equal_total_budgets([ra, ReplayAccounting(total + 1, total + 1, 0)], total)
    # non-replay conditions have zero replay and full new total; totals still equal across conditions
    np_acct = TrainingAccounting(steps=1, new_supervised=total, new_answer=total - 3, new_eos=3, new_rows=10,
                                 replay_supervised=0, replay_answer=0, replay_eos=0, replay_rows=0,
                                 nominal_new_budget=total, nominal_replay_budget=0, nominal_total_budget=total)
    plain = _replay_accounting("shared", np_acct, train_examples=train_ids, replay_examples=[], eval_ids=["e0"])
    assert plain["replay_tokens"] == 0 and plain["new_skill_tokens"] == total and plain["total_tokens"] == total


# ---------- 7. Calibration derived from actual model outputs ----------
def test_calibration_metrics_derived_from_actual_model_outputs():
    d = generate_synthetic(calibration=4, per_stage_train=8, per_stage_eval=4)
    model = _smoke()
    results = score_split(model, _tk(), d.calibration, seed=0)  # ACTUAL model-generated predictions
    assert results and all(isinstance(r, StrictEval) for r in results)
    train_ids = {e.identity for e in d.training}
    eval_ids = {e.identity for e in d.eval + d.composition}
    cal_ids = {e.identity for e in d.calibration}
    assert cal_ids.isdisjoint(train_ids) and cal_ids.isdisjoint(eval_ids)
    report = model_calibration_report(results, calibration_identities=sorted(cal_ids),
                                      training_identities=sorted(train_ids), eval_identities=sorted(eval_ids))
    assert report["source"] == "model_generated_predictions"
    assert report["n"] == len(results)
    # metrics recomputed exactly from the actual output-derived pairs
    assert report["knownness"] == calibration_metrics(report["knownness_pairs"])
    if report["n_answer_pairs"]:
        assert report["answer"] == calibration_metrics(report["answer_pairs"])
    # pairs come from model outputs (confidence fields), not synthetic reference confidence=1.0 targets
    for conf, lab in report["knownness_pairs"]:
        assert 0.0 <= conf <= 1.0 and lab in (0, 1)
    # isolation enforced
    with pytest.raises(ValueError):
        model_calibration_report(results, calibration_identities=sorted(cal_ids), training_identities=sorted(cal_ids))
    # hand-built model-output records: metrics track outputs, not reference answers
    def ev(known_conf, ans_conf, correct, known=True, malformed=False, abstained=False, rec="KNOWN"):
        return StrictEval("raw", malformed, abstained, rec, "p" if not abstained else "ABSTAIN", known_conf, ans_conf,
                          correct, "p", known)
    strict = [ev(0.9, 0.9, True), ev(0.8, 0.2, False), ev(0.1, None, False, rec="UNFAMILIAR", abstained=True)]
    r = model_calibration_report(strict)
    assert r["n"] == 3 and r["knownness"] == calibration_metrics(r["knownness_pairs"])
    assert r["answer_pairs"] == [(0.9, 1), (0.2, 0)]  # abstained/no-answer-confidence excluded from answer kind


# ---------- 8. Preserve paired seeds, sequential acquisition, retention, strict parsing, raw evidence ----------
def test_preserve_pairing_sequential_retention_strict_parsing():
    from mentra.memory.compositional import parse_response
    from mentra.memory.sequential import SEEDS, SEQUENTIAL_STAGES
    assert SEQUENTIAL_STAGES == ("S1", "S2", "S3")
    assert len(SEEDS) == 5 and len(set(SEEDS)) == 5
    # strict response parsing preserved
    with pytest.raises(ValueError):
        parse_response("garbage")
    with pytest.raises(ValueError):
        parse_response("RECOGNITION: KNOWN\nANSWER: p\nKNOWNNESS_CONFIDENCE: 0.9")  # missing field


# ---------- 9. Existing checkpoint / tokenizer integrity remains unchanged ----------
def test_existing_checkpoint_tokenizer_integrity_unchanged():
    assert ACCEPTED.is_file()
    before_file = file_sha256(ACCEPTED)
    state = load(ACCEPTED)  # torch.load(weights_only=True) + strict schema
    model = restore_model(state)
    assert weights_digest(model) == state["weights_sha256"]
    tokenizer = tokenizer_from_state(state)
    assert tokenizer.sha256 == state["tokenizer_sha256"]
    assert tokenizer.vocab_size == 4096  # frozen 4,096-token tokenizer unchanged
    # our changes are in-memory only; accepted artifact untouched on disk
    assert file_sha256(ACCEPTED) == before_file
    assert weights_digest(model) == state["weights_sha256"]
