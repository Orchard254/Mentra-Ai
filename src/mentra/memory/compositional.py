# ruff: noqa: E701,E702
"""Dataset-free pure harness for reviewed sequential compositional-learning design. Research-only `memory`; no torch/IO/dataset/training/accepted-artifact access. S1/S2/S3 + R(x,y); identity x template x context x combination splits; unknown/uncertainty; separate knownness vs answer calibration on disjoint `calibration`; replay accounting + integrity; absolute MME; paired+Holm EXPLORATORY stats. NOT executed. Actual learned composition + held-out evaluation UNVERIFIED until later integration."""
from __future__ import annotations
import math
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev
from typing import Callable, Iterable, Mapping, Sequence
SAME = "SAME"
DIFFERENT = "DIFFERENT"
Attribute = Callable[[str], object]
Transform = Callable[[object], object]
def relation_operator(x: object, y: object) -> str:
    return SAME if x == y else DIFFERENT
def compose_relation(attribute: Attribute, transform: Transform, x: str, y: str) -> str:
    return relation_operator(transform(attribute(x)), attribute(y))
KNOWN = "KNOWN"
UNFAMILIAR = "UNFAMILIAR"
UNCERTAIN = "UNCERTAIN"
ABSTAIN = "ABSTAIN"
NO_CONFIDENCE = "-"
RECOGNITIONS = (KNOWN, UNFAMILIAR, UNCERTAIN)
_FORBIDDEN_ANSWERS = frozenset({ABSTAIN, NO_CONFIDENCE, KNOWN, UNFAMILIAR, UNCERTAIN})
@dataclass(frozen=True)
class Response:
    recognition: str
    answer: str
    knownness_confidence: float
    answer_confidence: float | None
def _prob(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value): raise ValueError(f"{name} must be a finite probability")
    if not 0.0 <= float(value) <= 1.0: raise ValueError(f"{name} must be in [0,1]")
    return float(value)
def _answer_value(answer: object) -> str:
    if not isinstance(answer, str) or not answer.strip() or answer != answer.strip(): raise ValueError("answer must be a non-empty string without surrounding whitespace")
    return answer
def _validate_response(response: Response) -> None:
    if not isinstance(response, Response) or response.recognition not in RECOGNITIONS: raise ValueError("recognition must be KNOWN|UNFAMILIAR|UNCERTAIN")
    _prob(response.knownness_confidence, "KNOWNNESS_CONFIDENCE")
    if response.recognition == KNOWN:
        answer = _answer_value(response.answer)
        if answer in _FORBIDDEN_ANSWERS: raise ValueError("KNOWN requires a valid non-abstaining answer")
        _prob(response.answer_confidence, "ANSWER_CONFIDENCE")
    elif response.answer != ABSTAIN or response.answer_confidence is not None:
        raise ValueError("non-KNOWN requires ABSTAIN + ANSWER_CONFIDENCE '-'")
def make_response(recognition: str, answer: str, knownness_confidence: float, answer_confidence: float | None) -> Response:
    knownness = _prob(knownness_confidence, "KNOWNNESS_CONFIDENCE")
    if recognition not in RECOGNITIONS: raise ValueError("recognition must be KNOWN|UNFAMILIAR|UNCERTAIN")
    if recognition == KNOWN:
        answer = _answer_value(answer)
        if answer in _FORBIDDEN_ANSWERS: raise ValueError("KNOWN requires a valid non-abstaining answer")
        confidence: float | None = _prob(answer_confidence, "ANSWER_CONFIDENCE")
    else:
        if answer != ABSTAIN or answer_confidence is not None: raise ValueError("non-KNOWN requires ABSTAIN + no answer confidence ('-')")
        confidence = None
    return Response(recognition, answer, knownness, confidence)
def format_response(response: Response) -> str:
    _validate_response(response)
    p_ans = NO_CONFIDENCE if response.answer_confidence is None else f"{response.answer_confidence:.6f}"
    return f"RECOGNITION: {response.recognition}\nANSWER: {response.answer}\nKNOWNNESS_CONFIDENCE: {response.knownness_confidence:.6f}\nANSWER_CONFIDENCE: {p_ans}"
def _parse_float(raw: str, name: str) -> float:
    try: value = float(raw)
    except ValueError as exc: raise ValueError(f"{name} must be numeric") from exc
    return _prob(value, name)
def parse_response(text: str) -> Response:
    fields: dict[str, str] = {}
    for line in text.strip().splitlines():
        key, _, value = line.partition(":")
        key = key.strip().upper()
        if not key or key in fields: raise ValueError("malformed or duplicate response line")
        fields[key] = value.strip()
    if set(fields) != {"RECOGNITION", "ANSWER", "KNOWNNESS_CONFIDENCE", "ANSWER_CONFIDENCE"}: raise ValueError("response must contain exactly the four protocol fields")
    recognition = fields["RECOGNITION"]
    if recognition not in RECOGNITIONS: raise ValueError("recognition must be KNOWN|UNFAMILIAR|UNCERTAIN")
    knownness = _parse_float(fields["KNOWNNESS_CONFIDENCE"], "KNOWNNESS_CONFIDENCE")
    raw_ans = fields["ANSWER_CONFIDENCE"]
    if recognition == KNOWN:
        answer_confidence: float | None = _parse_float(raw_ans, "ANSWER_CONFIDENCE")
    else:
        if raw_ans != NO_CONFIDENCE: raise ValueError("ANSWER_CONFIDENCE must be exactly '-' when abstaining")
        answer_confidence = None
    return make_response(recognition, fields["ANSWER"], knownness, answer_confidence)
def is_reject_unfamiliar(response: Response) -> bool: return response.recognition == UNFAMILIAR and response.answer == ABSTAIN
def is_known_answer(response: Response) -> bool: return response.recognition == KNOWN and response.answer != ABSTAIN
@dataclass(frozen=True)
class SkillTask:
    name: str
    training_input: str
    predicts: str
    reusable_component: str
    held_out_reuse: str
SKILL_TASKS: Mapping[str, SkillTask] = {
    "S1": SkillTask("S1", "identity e in a training template", "a(e)", "identity->attribute map a(e)", "known e in unseen template/context -> a(e)"),
    "S2": SkillTask("S2", "attribute x + request T", "T(x)", "context-independent operator T", "T(a(e)) known e, unseen context; S1+S2 unseen combo"),
    "S3": SkillTask("S3", "attribute pair (x, y)", "R(x,y)=SAME iff x==y", "relation operator R (directly over attributes)", "R on unseen pair; S1+S2+S3 unseen combo")}
CONDITIONS = ("shared", "shared-replay", "shared-small", "stable-adaptive")
I_KNOWN = "I_known"
I_TRAIN_UNKNOWN = "I_train_unknown"
I_EVAL_UNFAMILIAR = "I_eval_unfamiliar"
I_AMBIGUOUS_TRAIN = "I_ambiguous_train"
I_AMBIGUOUS_EVAL = "I_ambiguous_eval"
I_CALIBRATION = "I_calibration"
IDENTITY_GROUPS = (I_KNOWN, I_TRAIN_UNKNOWN, I_EVAL_UNFAMILIAR, I_AMBIGUOUS_TRAIN, I_AMBIGUOUS_EVAL, I_CALIBRATION)
TPL_TRAIN = "TPL_train"
TPL_TEST = "TPL_test"
CTX_TRAIN = "CTX_train"
CTX_TEST = "CTX_test"
COMB_TRAIN = "COMB_train"
COMB_EVAL = "COMB_eval"
CALIBRATION_SPLIT = "calibration"
_CALIBRATION_DISJOINT = (I_KNOWN, I_TRAIN_UNKNOWN, I_EVAL_UNFAMILIAR, I_AMBIGUOUS_TRAIN, I_AMBIGUOUS_EVAL)
def assert_disjoint(name: str, *sets: Iterable[object]) -> None:
    seen: set[object] = set()
    for group in sets:
        for item in group:
            if item in seen: raise ValueError(f"leakage in {name}: {item!r} appears in more than one split")
            seen.add(item)
def validate_identity_splits(groups: Mapping[str, Iterable[str]]) -> None:
    for required in IDENTITY_GROUPS:
        if required not in groups: raise ValueError(f"missing identity split {required}")
    assert_disjoint("identities", *(set(groups[name]) for name in IDENTITY_GROUPS))
    for group in _CALIBRATION_DISJOINT:
        if set(groups[group]) & set(groups[I_CALIBRATION]): raise ValueError("calibration identities must be disjoint from training + eval identities")
    if set(groups[I_TRAIN_UNKNOWN]) & set(groups[I_EVAL_UNFAMILIAR]): raise ValueError("training-time unknown identities must differ from held-out unfamiliar identities")
def validate_template_splits(train: Iterable[str], test: Iterable[str]) -> None:
    assert_disjoint("templates", set(train), set(test))
def validate_context_splits(train: Iterable[str], test: Iterable[str]) -> None:
    assert_disjoint("contexts", set(train), set(test))
def validate_combination_splits(train: Iterable[str], eval_: Iterable[str]) -> None:
    assert_disjoint("combinations", set(train), set(eval_))
def assert_no_answer_leakage(train_pairs: Iterable[tuple[str, str]], eval_pairs: Iterable[tuple[str, str]]) -> None:
    train = {(c, a) for c, a in train_pairs}
    leaked = {(c, a) for c, a in eval_pairs if (c, a) in train}
    if leaked: raise ValueError(f"answer leakage: eval pair(s) memorized in train: {sorted(leaked)[:3]}")
@dataclass(frozen=True)
class RecognitionRecord:
    truth_known: bool
    response: Response
def _auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg: return float("nan")
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))
def _f1_unfamiliar(records: Sequence[RecognitionRecord], tn: int, fp: int) -> float:
    ktu = sum(1 for r in records if r.truth_known and r.response.recognition == UNFAMILIAR)
    precision, recall = tn / max(tn + ktu, 1), tn / max(tn + fp, 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)
def recognition_metrics(records: Sequence[RecognitionRecord]) -> dict[str, float]:
    tp = sum(1 for r in records if r.truth_known and r.response.recognition == KNOWN)
    fn = sum(1 for r in records if r.truth_known and r.response.recognition != KNOWN)
    tn = sum(1 for r in records if not r.truth_known and r.response.recognition == UNFAMILIAR)
    fp = sum(1 for r in records if not r.truth_known and r.response.recognition != UNFAMILIAR)
    known = [r.response.knownness_confidence for r in records if r.truth_known]
    unknown = [r.response.knownness_confidence for r in records if not r.truth_known]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    n = max(len(records), 1)
    return {
        "recognition_accuracy": (tp + tn) / n, "false_acceptance_rate": fp / max(fp + tn, 1),
        "false_rejection_rate": fn / max(fn + tp, 1),
        "f1_unfamiliar": _f1_unfamiliar(records, tn, fp), "f1_known": f1,
        "auroc_knownness": _auroc(known, unknown), "abstain_on_unfamiliar_rate": tn / max(tn + fp, 1),
    }
def false_acceptance(records_unfamiliar: Sequence[RecognitionRecord]) -> float:
    if not records_unfamiliar: return 0.0
    bad = sum(1 for r in records_unfamiliar if not is_reject_unfamiliar(r.response))
    return bad / len(records_unfamiliar)
def answer_accuracy(records: Sequence[tuple[str, Response]]) -> float:
    answered = [(t, r) for t, r in records if is_known_answer(r)]
    if not answered: return 0.0
    return sum(1 for t, r in answered if r.answer == t) / len(answered)
@dataclass(frozen=True)
class CalibrationExample:
    confidence: float
    label: int
    identity: str
    known: bool
    answered: bool
@dataclass(frozen=True)
class Calibrator:
    kind: str
    fitted_on: str
    n_bins: int
    edges: tuple[float, ...]
    bin_values: tuple[float, ...]
    base_rate: float
def assert_calibration_isolation(calibration_identities: Iterable[str], training_identities: Iterable[str], eval_identities: Iterable[str]) -> None:
    assert_disjoint("calibration", set(calibration_identities), set(training_identities), set(eval_identities))
def _binned(pairs: Sequence[tuple[float, int]], n_bins: int) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    edges = tuple(i / n_bins for i in range(n_bins + 1))
    base = sum(label for _, label in pairs) / len(pairs)
    values = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = [lab for conf, lab in pairs if (lo <= conf < hi) or (b == n_bins - 1 and conf == hi)]
        values.append(sum(in_bin) / len(in_bin) if in_bin else base)
    return edges, tuple(values), base
def fit_calibrator(examples: Sequence[CalibrationExample], *, kind: str, split: str, n_bins: int = 10,
                   calibration_identities: Iterable[str], training_identities: Iterable[str], eval_identities: Iterable[str]) -> Calibrator:
    if split != CALIBRATION_SPLIT: raise ValueError("calibration must be fit only on the separate `calibration` split")
    cal_ids = set(calibration_identities)
    assert_calibration_isolation(cal_ids, training_identities, eval_identities)
    if kind not in ("knownness", "answer"): raise ValueError("kind must be 'knownness' or 'answer'")
    if type(n_bins) is not int or n_bins < 1 or not examples: raise ValueError("need examples and integer n_bins>=1")
    checked: list[tuple[float, int]] = []
    for e in examples:
        if not isinstance(e, CalibrationExample) or e.identity not in cal_ids: raise ValueError("calibration example identity must be in `calibration` split")
        if type(e.known) is not bool or type(e.answered) is not bool: raise ValueError("known/answered flags must be boolean")
        conf = _prob(e.confidence, "confidence")
        if type(e.label) is not int or e.label not in (0, 1): raise ValueError("calibration label must be integer 0/1")
        if kind == "knownness" and e.label != int(e.known): raise ValueError("knownness label must match known flag")
        if kind == "answer" and (not e.known or not e.answered): raise ValueError("answer calibration requires answered-known examples")
        checked.append((conf, e.label))
    labels = {lab for _, lab in checked}
    if kind == "knownness" and {e.known for e in examples} != {False, True}: raise ValueError("knownness calibration needs both known + unfamiliar examples")
    if labels != {0, 1}: raise ValueError(f"{kind} calibration needs both label classes {{0,1}}")
    edges, values, base = _binned(checked, n_bins)
    return Calibrator(kind, split, n_bins, edges, values, base)
def apply_calibrator(calibrator: Calibrator, confidence: float) -> float:
    p = _prob(confidence, "confidence")
    return calibrator.bin_values[min(int(p * calibrator.n_bins), calibrator.n_bins - 1)]
def _checked_pairs(pairs: Sequence[tuple[float, int]]) -> list[tuple[float, int]]:
    if not pairs: raise ValueError("no pairs")
    out = []
    for conf, label in pairs:
        if type(label) is not int or label not in (0, 1): raise ValueError("label must be integer 0/1 (not bool)")
        out.append((_prob(conf, "confidence"), label))
    return out
def calibration_metrics(pairs: Sequence[tuple[float, int]], n_bins: int = 10) -> dict[str, float]:
    checked = _checked_pairs(pairs)
    if type(n_bins) is not int or n_bins < 1: raise ValueError("n_bins must be integer >=1")
    n = len(checked)
    brier = sum((conf - label) ** 2 for conf, label in checked) / n
    edges = [i / n_bins for i in range(n_bins + 1)]
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = [(c, lab) for c, lab in checked if (lo <= c < hi) or (b == n_bins - 1 and c == hi)]
        if in_bin:
            acc = sum(lab for _, lab in in_bin) / len(in_bin)
            conf = sum(c for c, _ in in_bin) / len(in_bin)
            ece += len(in_bin) / n * abs(acc - conf)
    return {"brier": brier, "ece": ece, "n": float(n)}
def risk_coverage(pairs: Sequence[tuple[float, int]], thresholds: Sequence[float] | None = None) -> list[dict[str, float]]:
    checked = _checked_pairs(pairs)
    n = len(checked)
    overall_risk = 1.0 - sum(lab for _, lab in checked) / n
    if thresholds is None: thresholds = sorted({0.0, 1.0, *(c for c, _ in checked)})
    rows = []
    for t in thresholds:
        thr = _prob(t, "threshold")
        answered = [lab for c, lab in checked if c >= thr]
        acc = sum(answered) / len(answered) if answered else math.nan
        rows.append({"threshold": thr, "answered": float(len(answered)), "coverage": len(answered) / n,
                     "selective_accuracy": acc, "selective_risk": (1.0 - acc) if answered else math.nan, "overall_risk": overall_risk})
    return rows
REPLAY_FRACTION = 0.15
REPLAY_CONDITION = "shared-replay"
@dataclass(frozen=True)
class ReplayAccounting:
    total_tokens: int
    new_skill_tokens: int
    replay_tokens: int
def _int(name: str, value: object, lo: int) -> int:
    if type(value) is not int or value < lo: raise ValueError(f"{name} must be int >= {lo}")
    return value
def assert_replay_integrity(replay: Iterable[object], training: Iterable[object], evaluation: Iterable[object]) -> None:
    replay_set, train_set, eval_set = set(replay), set(training), set(evaluation)
    if not replay_set <= train_set: raise ValueError("replay examples must come from training data")
    if replay_set & eval_set: raise ValueError("evaluation examples must never enter replay")
def replay_accounting(total_tokens: int, replay_tokens: int, *, condition: str, total_budget: int,
                      replay_examples: Sequence[object] = (), training_examples: Sequence[object] = (), evaluation_examples: Sequence[object] = ()) -> ReplayAccounting:
    total = _int("total_tokens", total_tokens, 1)
    replay = _int("replay_tokens", replay_tokens, 0)
    budget = _int("total_budget", total_budget, 1)
    if replay > total or total != budget: raise ValueError("total_tokens must equal positive total_budget; 0<=replay<=total")
    if condition != REPLAY_CONDITION and replay != 0: raise ValueError("only shared-replay may have replay_tokens>0")
    if condition == REPLAY_CONDITION:
        if replay == 0: raise ValueError("shared-replay needs replay_tokens>0 when budget nonzero")
        if replay != int(total * REPLAY_FRACTION): raise ValueError("shared-replay replay_tokens == int(total*REPLAY_FRACTION=0.15) within equal total")
    if replay > 0:
        if len(replay_examples) != replay or not training_examples: raise ValueError("positive replay needs a replay list matching replay_tokens + training")
        assert_replay_integrity(replay_examples, training_examples, evaluation_examples)
    account = ReplayAccounting(total, total - replay, replay)
    if account.new_skill_tokens + account.replay_tokens != account.total_tokens: raise ValueError("new_skill_tokens + replay_tokens != total_tokens")
    return account
def assert_equal_total_budgets(accounts: Iterable[ReplayAccounting], total_budget: int) -> None:
    budget = _int("total_budget", total_budget, 1)
    for a in accounts:
        if not isinstance(a, ReplayAccounting): raise ValueError("expected ReplayAccounting")
        total = _int("total_tokens", a.total_tokens, 1)
        new = _int("new_skill_tokens", a.new_skill_tokens, 0)
        replay = _int("replay_tokens", a.replay_tokens, 0)
        if new + replay != total or total != budget: raise ValueError("equal total budgets required; new+replay==total==total_budget")
PRIMARY_LEFT = "stable-adaptive"
PRIMARY_RIGHT = "shared-small"
FULL_MODEL_REFERENCE = "shared"
REHEARSAL_BENCHMARK = "shared-replay"
def comparison_hierarchy() -> dict[str, object]:
    return {"primary_architectural": f"{PRIMARY_LEFT} vs {PRIMARY_RIGHT}", "full_model_reference": FULL_MODEL_REFERENCE,
            "practical_rehearsal_benchmark": REHEARSAL_BENCHMARK, "not_required_to_beat_replay_every_endpoint": True,
            "separate_axes": ("acquisition", "transfer", "composition", "retention/forgetting", "unknown/uncertain", "efficiency"),
            "transfer_composition_separate_from_retention": True}
MIN_MEANINGFUL_EFFECT = 0.10
N_SEEDS = 5
ALPHA = 0.05
POWER = 0.80
EXPLORATORY = "exploratory"
SUPPORTS = "SUPPORTS-EXPLORATORY"
WEAKENS = "WEAKENS"
FALSIFIES = "FALSIFIES"
UNDERPOWERED = "UNDERPOWERED-INCONCLUSIVE"
def paired_differences(left: Sequence[float], right: Sequence[float]) -> list[float]:
    if len(left) != len(right) or not left: raise ValueError("paired comparison needs equal non-empty sequences")
    return [a - b for a, b in zip(left, right)]
def paired_variance(diffs: Sequence[float]) -> float:
    if len(diffs) < 2: raise ValueError("need >=2 paired seeds to estimate variance")
    return stdev(diffs) ** 2
def d_z(diffs: Sequence[float]) -> float:
    if len(diffs) < 2: raise ValueError("d_z needs >=2 paired seeds")
    sd = stdev(diffs)
    return (fmean(diffs) / sd) if sd > 0 else math.nan
def _z(p: float) -> float: return NormalDist().inv_cdf(p)
def required_paired_n(mme: float, sd_d: float, *, alpha_adj: float, power: float = POWER) -> float:
    if mme <= 0 or sd_d <= 0 or not 0 < alpha_adj < 1: return math.inf
    dz = mme / sd_d
    return (_z(1 - alpha_adj / 2) + _z(power)) ** 2 / dz ** 2
def paired_power(mme: float, sd_d: float, n: int, *, alpha_adj: float) -> float:
    if sd_d <= 0 or n < 2 or not 0 < alpha_adj < 1: return float("nan")
    return NormalDist().cdf(math.sqrt(n) * (mme / sd_d) - _z(1 - alpha_adj / 2))
def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    for name, p in pvalues.items(): _prob(p, f"p-value for {name!r}")
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out
def alpha_adj_family(alpha: float, k_endpoints: int) -> float:
    if k_endpoints < 1: raise ValueError("k_endpoints>=1")
    return alpha / k_endpoints
@dataclass(frozen=True)
class PairedTestResult:
    p_value: float
    adjusted_p_value: float
    direction: str
    n: int
    paired: bool
    holm_applied: bool
    family_size: int
    achieved_power: float
    procedure: str = "paired_t_normal_approx+holm"
    ci_low: float = math.nan; ci_high: float = math.nan
def paired_t_result(diffs: Sequence[float], *, adjusted_p_value: float, family_size: int, achieved_power: float,
                    holm_applied: bool = True, paired: bool = True) -> PairedTestResult:
    if len(diffs) < 2: raise ValueError("paired test needs >=2 paired differences")
    values = []
    for d in diffs:
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d): raise ValueError("paired differences must be finite numbers")
        values.append(float(d))
    n = len(values)
    mean = fmean(values)
    sd = stdev(values)
    p_value = min(1.0, max(0.0, 2.0 * (1.0 - NormalDist().cdf(abs(mean / (sd / math.sqrt(n))))) if sd > 0 else (0.0 if mean != 0 else 1.0)))
    direction = "positive" if mean > 0 else "negative" if mean < 0 else "none"
    adjusted = _prob(adjusted_p_value, "adjusted_p_value")
    if type(family_size) is not int or family_size < 1: raise ValueError("family_size must be int >=1")
    if isinstance(achieved_power, bool) or not isinstance(achieved_power, (int, float)): raise ValueError("achieved_power must be a number")
    if type(holm_applied) is not bool or type(paired) is not bool: raise ValueError("holm_applied/paired must be bool")
    half = _z(1.0 - alpha_adj_family(ALPHA, family_size) / 2.0) * sd / math.sqrt(n) if sd > 0 else 0.0  # multiplicity-adjusted CI: z_{1-alpha_adj/2}, alpha_adj=ALPHA/family_size (Holm-consistent); boundary vs MME tested in classify_result
    return PairedTestResult(p_value, adjusted, direction, n, paired, holm_applied, family_size, float(achieved_power), "paired_t_normal_approx+holm", mean - half, mean + half)
def _validated_paired_test(pt: PairedTestResult) -> None:
    if not isinstance(pt, PairedTestResult): raise ValueError("paired_test result object required; bare significance boolean not accepted")
    _prob(pt.p_value, "p_value")
    _prob(pt.adjusted_p_value, "adjusted_p_value")
    if isinstance(pt.achieved_power, bool) or not isinstance(pt.achieved_power, (int, float)) or not math.isfinite(pt.achieved_power): raise ValueError("achieved_power must be a finite number (diagnostic only, not a gate)")
    if pt.direction not in ("positive", "negative", "none"): raise ValueError("direction must be positive|negative|none")
    if not isinstance(pt.procedure, str) or not pt.procedure.strip(): raise ValueError("procedure name required")
    if type(pt.n) is not int or pt.n < 2 or type(pt.family_size) is not int or pt.family_size < 1: raise ValueError("invalid n/family_size")
    if pt.paired is not True or pt.holm_applied is not True: raise ValueError("paired + Holm-adjusted statistical procedure required")
def _effect(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0: raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)
def _mme_bound(pt: PairedTestResult, mme: float) -> int:
    if not (math.isfinite(pt.ci_low) and math.isfinite(pt.ci_high)): return 0
    if pt.adjusted_p_value <= ALPHA and pt.direction == "positive" and pt.ci_low > mme: return 1
    return -1 if pt.ci_high < mme else 0
def classify_result(*, transfer_effect: float, composition_effect: float, retention_effect: float, acquisition_effect: float, mme: float,
                    paired_test: PairedTestResult, no_worse_retention: bool, non_inferior_acquisition: bool, leakage_clear: bool,
                    negative_controls_flat: bool, not_compute_only: bool, transfer_test: PairedTestResult | None = None, composition_test: PairedTestResult | None = None) -> str:
    transfer = _effect(transfer_effect, "transfer_effect"); composition = _effect(composition_effect, "composition_effect"); _effect(retention_effect, "retention_effect"); _effect(acquisition_effect, "acquisition_effect")
    if isinstance(mme, bool) or not isinstance(mme, (int, float)) or not math.isfinite(mme) or not MIN_MEANINGFUL_EFFECT <= mme <= 1.0: raise ValueError("invalid mme: need MIN_MEANINGFUL_EFFECT<=mme<=1")
    _validated_paired_test(paired_test); t_pt = transfer_test or paired_test; c_pt = composition_test or paired_test; _validated_paired_test(t_pt); _validated_paired_test(c_pt)
    if not (leakage_clear and negative_controls_flat): return FALSIFIES
    if paired_test.adjusted_p_value <= ALPHA and paired_test.direction == "negative": return FALSIFIES
    t_b = _mme_bound(t_pt, mme); c_b = _mme_bound(c_pt, mme)
    if t_b == 1 and c_b == 1 and transfer >= mme and composition >= mme and no_worse_retention and non_inferior_acquisition and not_compute_only: return SUPPORTS
    return WEAKENS if t_b == -1 or c_b == -1 else UNDERPOWERED
