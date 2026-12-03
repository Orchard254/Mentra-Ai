"""Dataset-free pure harness for the reviewed sequential compositional-learning design.

Research-only `memory`; no torch/IO/dataset/training/accepted-artifact access.
S1/S2/S3 + S3 `R(x,y)`; identity-exposure x template-exposure splits; unknown/
uncertainty; separate knownness vs answer calibration; replay accounting;
comparison hierarchy; absolute MME; EXPLORATORY power. Not executed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev
from typing import Callable, Iterable, Mapping, Sequence

SAME = "SAME"
DIFFERENT = "DIFFERENT"
Attribute = Callable[[str], object]   # S1 supplies a(e)
Transform = Callable[[object], object]  # S2 supplies T

def relation_operator(x: object, y: object) -> str:
    """R(x, y) = SAME if x == y else DIFFERENT. Same operator in S3 train + eval."""
    return SAME if x == y else DIFFERENT

def compose_relation(attribute: Attribute, transform: Transform, x: str, y: str) -> str:
    """R(T(a(x)), a(y)); requires S1 `a`, S2 `T`, S3 `R`. Unseen combination is NOT retrieval."""
    return relation_operator(transform(attribute(x)), attribute(y))

KNOWN = "KNOWN"
UNFAMILIAR = "UNFAMILIAR"
UNCERTAIN = "UNCERTAIN"
ABSTAIN = "ABSTAIN"
NO_CONFIDENCE = "-"
RECOGNITIONS = (KNOWN, UNFAMILIAR, UNCERTAIN)

@dataclass(frozen=True)
class Response:
    recognition: str
    answer: str
    knownness_confidence: float          # P(identity known), calibrated on `calibration`
    answer_confidence: float | None      # P(answer correct | answering), calibrated on `calibration`

def _prob(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite probability")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0,1]")
    return float(value)

def make_response(
    recognition: str, answer: str, knownness_confidence: float, answer_confidence: float | None
) -> Response:
    if recognition not in RECOGNITIONS:
        raise ValueError("recognition must be KNOWN|UNFAMILIAR|UNCERTAIN")
    knownness = _prob(knownness_confidence, "KNOWNNESS_CONFIDENCE")
    if answer == ABSTAIN or recognition != KNOWN:
        if answer_confidence is not None:
            raise ValueError("ANSWER_CONFIDENCE must be '-' when not answering")
        return Response(recognition, answer, knownness, None)
    return Response(recognition, answer, knownness, _prob(answer_confidence, "ANSWER_CONFIDENCE"))  # type: ignore[arg-type]

def format_response(response: Response) -> str:
    p_ans = NO_CONFIDENCE if response.answer_confidence is None else f"{response.answer_confidence:.6f}"
    return (f"RECOGNITION: {response.recognition}\nANSWER: {response.answer}\n"
            f"KNOWNNESS_CONFIDENCE: {response.knownness_confidence:.6f}\nANSWER_CONFIDENCE: {p_ans}")

def parse_response(text: str) -> Response:
    """Strict parser for the four-line protocol; rejects malformed/extra fields."""
    fields: dict[str, str] = {}
    for line in text.strip().splitlines():
        key, _, value = line.partition(":")
        key = key.strip().upper()
        if not key or key in fields:
            raise ValueError("malformed or duplicate response line")
        fields[key] = value.strip()
    required = {"RECOGNITION", "ANSWER", "KNOWNNESS_CONFIDENCE", "ANSWER_CONFIDENCE"}
    if set(fields) != required:
        raise ValueError("response must contain exactly the four protocol fields")
    knownness = _prob(float(fields["KNOWNNESS_CONFIDENCE"]), "KNOWNNESS_CONFIDENCE")
    raw_ans = fields["ANSWER_CONFIDENCE"]
    answering = fields["RECOGNITION"] == KNOWN and fields["ANSWER"] != ABSTAIN
    if answering:
        answer_confidence: float | None = _prob(float(raw_ans), "ANSWER_CONFIDENCE")
    else:
        if raw_ans not in (NO_CONFIDENCE, ""):
            raise ValueError("ANSWER_CONFIDENCE must be '-' when not answering")
        answer_confidence = None
    return make_response(fields["RECOGNITION"], fields["ANSWER"], knownness, answer_confidence)

def is_reject_unfamiliar(response: Response) -> bool:
    return response.recognition == UNFAMILIAR and response.answer == ABSTAIN

def is_known_answer(response: Response) -> bool:
    return response.recognition == KNOWN and response.answer != ABSTAIN

@dataclass(frozen=True)
class SkillTask:
    name: str
    training_input: str
    predicts: str
    reusable_component: str
    held_out_reuse: str

SKILL_TASKS: Mapping[str, SkillTask] = {
    "S1": SkillTask("S1", "identity e in a training template", "a(e)", "identity->attribute map a(e)",
                    "known e in unseen template/context -> a(e)"),
    "S2": SkillTask("S2", "attribute x + request T", "T(x)", "context-independent operator T",
                    "T(a(e)) known e, unseen context; S1+S2 unseen combo"),
    "S3": SkillTask("S3", "attribute pair (x, y)", "R(x,y)=SAME iff x==y", "relation operator R (directly over attributes)",
                    "R on unseen pair; S1+S2+S3 unseen combo"),
}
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
COMB_TRAIN = "COMB_train"
COMB_EVAL = "COMB_eval"
CALIBRATION_SPLIT = "calibration"
_CALIBRATION_DISJOINT = (I_KNOWN, I_TRAIN_UNKNOWN, I_EVAL_UNFAMILIAR, I_AMBIGUOUS_TRAIN, I_AMBIGUOUS_EVAL)

def assert_disjoint(name: str, *sets: Iterable[object]) -> None:
    seen: set[object] = set()
    for group in sets:
        for item in group:
            if item in seen:
                raise ValueError(f"leakage in {name}: {item!r} appears in more than one split")
            seen.add(item)

def validate_identity_splits(groups: Mapping[str, Iterable[str]]) -> None:
    """Four+ separate identity groups + calibration; disjoint; no identity leakage."""
    for required in IDENTITY_GROUPS:
        if required not in groups:
            raise ValueError(f"missing identity split {required}")
    assert_disjoint("identities", *(set(groups[name]) for name in IDENTITY_GROUPS))
    for group in _CALIBRATION_DISJOINT:
        if set(groups[group]) & set(groups[I_CALIBRATION]):
            raise ValueError("calibration identities must be disjoint from training + eval identities")
    if set(groups[I_TRAIN_UNKNOWN]) & set(groups[I_EVAL_UNFAMILIAR]):
        raise ValueError("training-time unknown identities must differ from held-out unfamiliar identities")

def validate_template_splits(train: Iterable[str], test: Iterable[str]) -> None:
    """Identity exposure is separate from text/template exposure."""
    assert_disjoint("templates", set(train), set(test))

def validate_combination_splits(train: Iterable[str], eval_: Iterable[str]) -> None:
    """Composition eval uses learned components in unseen combinations."""
    assert_disjoint("combinations", set(train), set(eval_))

def assert_no_answer_leakage(train_pairs: Iterable[tuple[str, str]], eval_pairs: Iterable[tuple[str, str]]) -> None:
    """No (context, answer) pair in eval appears in train; labels like SAME are shared, not leaked."""
    train = {(c, a) for c, a in train_pairs}
    leaked = {(c, a) for c, a in eval_pairs if (c, a) in train}
    if leaked:
        raise ValueError(f"answer leakage: eval pair(s) memorized in train: {sorted(leaked)[:3]}")

@dataclass(frozen=True)
class RecognitionRecord:
    truth_known: bool          # identity in I_known vs unfamiliar/unknown
    response: Response

def _auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def _f1_unfamiliar(records: Sequence[RecognitionRecord], tn: int, fp: int) -> float:
    """F1 for UNFAMILIAR positive: tp=tn; fp=known->UNFAMILIAR; fn=unfamiliar->not-UNFAMILIAR."""
    known_to_unfamiliar = sum(1 for r in records if r.truth_known and r.response.recognition == UNFAMILIAR)
    precision = tn / max(tn + known_to_unfamiliar, 1)
    recall = tn / max(tn + fp, 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)

def recognition_metrics(records: Sequence[RecognitionRecord]) -> dict[str, float]:
    """Known vs unfamiliar recognition; uses KNOWNNESS_CONFIDENCE; independent of answer."""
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
        "recognition_accuracy": (tp + tn) / n,
        "false_acceptance_rate": fp / max(fp + tn, 1),       # unfamiliar accepted
        "false_rejection_rate": fn / max(fn + tp, 1),         # known rejected
        "f1_unfamiliar": _f1_unfamiliar(records, tn, fp),
        "f1_known": f1,
        "auroc_knownness": _auroc(known, unknown),
        "abstain_on_unfamiliar_rate": tn / max(tn + fp, 1),
    }

def false_acceptance(records_unfamiliar: Sequence[RecognitionRecord]) -> float:
    """Unfamiliar accepted as known / produces a value instead of UNFAMILIAR+ABSTAIN."""
    if not records_unfamiliar:
        return 0.0
    bad = sum(1 for r in records_unfamiliar if not is_reject_unfamiliar(r.response))
    return bad / len(records_unfamiliar)

def answer_accuracy(records: Sequence[tuple[str, Response]]) -> float:
    """Exact-match answer correctness CONDITIONAL on answering known; separate from rejection."""
    answered = [(t, r) for t, r in records if is_known_answer(r)]
    if not answered:
        return 0.0
    return sum(1 for t, r in answered if r.answer == t) / len(answered)

@dataclass(frozen=True)
class Calibrator:
    kind: str                 # "knownness" | "answer"
    fitted_on: str            # must == CALIBRATION_SPLIT
    n_bins: int
    edges: tuple[float, ...]
    bin_values: tuple[float, ...]
    base_rate: float

def assert_calibration_isolation(
    calibration_identities: Iterable[str], training_identities: Iterable[str] = (), eval_identities: Iterable[str] = ()
) -> None:
    """Calibration identities disjoint from training + final eval identities (incl. unfamiliar)."""
    assert_disjoint("calibration", set(calibration_identities), set(training_identities), set(eval_identities))

def fit_calibrator(
    pairs: Sequence[tuple[float, int]], *, kind: str, split: str, n_bins: int = 10,
    calibration_identities: Iterable[str] | None = None, training_identities: Iterable[str] = (),
    eval_identities: Iterable[str] = ()
) -> Calibrator:
    """Fit on SEPARATE `calibration` only; never eval labels. split string + optional identity disjointness checked."""
    if split != CALIBRATION_SPLIT:
        raise ValueError("calibration must be fit only on the separate `calibration` split")
    if calibration_identities is not None:
        assert_calibration_isolation(calibration_identities, training_identities, eval_identities)
    if kind not in ("knownness", "answer"):
        raise ValueError("kind must be 'knownness' or 'answer'")
    if n_bins < 1 or not pairs:
        raise ValueError("need pairs and n_bins>=1")
    for conf, label in pairs:
        _prob(conf, "confidence")
        if label not in (0, 1):
            raise ValueError("calibration label must be 0/1")
    edges = tuple(i / n_bins for i in range(n_bins + 1))
    base = sum(label for _, label in pairs) / len(pairs)
    values = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = [label for conf, label in pairs if (lo <= conf < hi) or (b == n_bins - 1 and conf == hi)]
        values.append(sum(in_bin) / len(in_bin) if in_bin else base)
    return Calibrator(kind, split, n_bins, edges, tuple(values), base)

def apply_calibrator(calibrator: Calibrator, confidence: float) -> float:
    p = _prob(confidence, "confidence")
    idx = min(int(p * calibrator.n_bins), calibrator.n_bins - 1)
    return calibrator.bin_values[idx]

def calibration_metrics(pairs: Sequence[tuple[float, int]], n_bins: int = 10) -> dict[str, float]:
    """Brier + ECE on a disjoint set; no fitting on eval labels. pairs=(conf,label)."""
    if not pairs:
        raise ValueError("no pairs")
    n = len(pairs)
    brier = sum((conf - label) ** 2 for conf, label in pairs) / n
    edges = [i / n_bins for i in range(n_bins + 1)]
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = [(c, lab) for c, lab in pairs if (lo <= c < hi) or (b == n_bins - 1 and c == hi)]
        if in_bin:
            acc = sum(lab for _, lab in in_bin) / len(in_bin)
            conf = sum(c for c, _ in in_bin) / len(in_bin)
            ece += len(in_bin) / n * abs(acc - conf)
    return {"brier": brier, "ece": ece, "n": float(n)}

REPLAY_FRACTION = 0.15
REPLAY_CONDITION = "shared-replay"

@dataclass(frozen=True)
class ReplayAccounting:
    total_tokens: int
    new_skill_tokens: int
    replay_tokens: int

def replay_accounting(total_tokens: int, replay_tokens: int, *, condition: str) -> ReplayAccounting:
    """Each skill introduced once; only `shared-replay` revisits seen train examples; totals equal."""
    if total_tokens < 1 or not 0 <= replay_tokens <= total_tokens:
        raise ValueError("invalid token totals")
    if condition != REPLAY_CONDITION and replay_tokens != 0:
        raise ValueError("only shared-replay may have replay_tokens>0")
    if condition == REPLAY_CONDITION and replay_tokens != int(total_tokens * REPLAY_FRACTION):
        raise ValueError("shared-replay must keep total equal with replay_fraction=0.15 within budget")
    return ReplayAccounting(total_tokens, total_tokens - replay_tokens, replay_tokens)

PRIMARY_LEFT = "stable-adaptive"
PRIMARY_RIGHT = "shared-small"
FULL_MODEL_REFERENCE = "shared"
REHEARSAL_BENCHMARK = "shared-replay"

def comparison_hierarchy() -> dict[str, object]:
    return {
        "primary_architectural": f"{PRIMARY_LEFT} vs {PRIMARY_RIGHT}",
        "full_model_reference": FULL_MODEL_REFERENCE,
        "practical_rehearsal_benchmark": REHEARSAL_BENCHMARK,
        "not_required_to_beat_replay_every_endpoint": True,
        "separate_axes": ("acquisition", "transfer", "composition", "retention/forgetting",
                          "unknown/uncertain", "efficiency"),
        "transfer_composition_separate_from_retention": True,
    }

MIN_MEANINGFUL_EFFECT = 0.10          # +10 percentage points ABSOLUTE task accuracy
RETENTION_NONINFERIORITY = 0.02
N_SEEDS = 5
ALPHA = 0.05
POWER = 0.80
EXPLORATORY = "exploratory"           # n=5, no a-priori defensible sigma_d -> NOT confirmatory
SUPPORTS = "SUPPORTS-EXPLORATORY"
WEAKENS = "WEAKENS"
FALSIFIES = "FALSIFIES"
UNDERPOWERED = "UNDERPOWERED-INCONCLUSIVE"

def paired_differences(left: Sequence[float], right: Sequence[float]) -> list[float]:
    if len(left) != len(right) or not left:
        raise ValueError("paired comparison needs equal non-empty sequences")
    return [a - b for a, b in zip(left, right)]

def paired_variance(diffs: Sequence[float]) -> float:
    """Sample variance of per-seed paired differences; df = n-1. Noisy at n=5."""
    if len(diffs) < 2:
        raise ValueError("need >=2 paired seeds to estimate variance")
    return stdev(diffs) ** 2

def d_z(diffs: Sequence[float]) -> float:
    """Standardized paired effect; NOT interchangeable with absolute MME. nan if sd==0."""
    if len(diffs) < 2:
        raise ValueError("d_z needs >=2 paired seeds")
    sd = stdev(diffs)
    return (fmean(diffs) / sd) if sd > 0 else math.nan

def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)

def required_paired_n(mme: float, sd_d: float, *, alpha_adj: float, power: float = POWER) -> float:
    """n for paired test, normal approx; absolute MME / sd_d. NOT d_z itself."""
    if mme <= 0 or sd_d <= 0 or not 0 < alpha_adj < 1:
        return math.inf
    dz = mme / sd_d
    return (_z(1 - alpha_adj / 2) + _z(power)) ** 2 / dz ** 2

def paired_power(mme: float, sd_d: float, n: int, *, alpha_adj: float) -> float:
    """Achieved power at observed sd_d + n; normal approximation (honest, not exact t)."""
    if sd_d <= 0 or n < 2 or not 0 < alpha_adj < 1:
        return float("nan")
    dz = mme / sd_d
    return NormalDist().cdf(math.sqrt(n) * dz - _z(1 - alpha_adj / 2))

def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down FWER adjustment across the pre-registered primary family."""
    for name, p in pvalues.items():
        if isinstance(p, bool) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value for {name!r} must be a finite probability in [0,1]")
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[name] = running
    return out

def alpha_adj_family(alpha: float, k_endpoints: int) -> float:
    """Conservative per-test alpha within a family of K primary endpoints."""
    if k_endpoints < 1:
        raise ValueError("k_endpoints>=1")
    return alpha / k_endpoints

def classify_result(
    *, effect_abs: float, mme: float, adjusted_significant: bool, achieved_power: float,
    consistent_sign: bool, non_inferior_acquisition: bool, no_worse_retention: bool,
    leakage_clear: bool, negative_controls_flat: bool, not_compute_only: bool, powered: bool
) -> str:
    """SUPPORTS-EXPLORATORY / WEAKENS / FALSIFIES / UNDERPOWERED-INCONCLUSIVE. p<.05 not proof."""
    if not powered or not math.isfinite(achieved_power) or achieved_power < POWER:
        return UNDERPOWERED
    if not (leakage_clear and negative_controls_flat):
        return FALSIFIES
    if (effect_abs >= mme and adjusted_significant and consistent_sign and non_inferior_acquisition
            and no_worse_retention and not_compute_only):
        return SUPPORTS
    if effect_abs <= 0 and adjusted_significant and powered:
        return FALSIFIES
    return WEAKENS
