# ruff: noqa: E701,E702
"""Dataset-free research harness; no training, data or accepted-artifact access. S1/S2/S3 composition, disjoint splits, uncertainty, calibration and replay checks. The primary claim has exactly two co-primary endpoints: paired transfer and composition. One procedure computes both raw p-values, Holm adjustment and Bonferroni simultaneous intervals for that family. Five paired seeds are exploratory, not confirmatory. Actual learned composition remains unverified."""
from __future__ import annotations
import math
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev
from typing import Callable, Iterable, Mapping, Sequence
from .guardrails import GuardrailFamily, validate_guardrail_family
from .calibration import (CalibrationExample as CalibrationExample, Calibrator as Calibrator, assert_calibration_isolation as assert_calibration_isolation, fit_calibrator as fit_calibrator, apply_calibrator as apply_calibrator, calibration_metrics as calibration_metrics, risk_coverage as risk_coverage)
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
PRIMARY_ENDPOINTS = ("transfer", "composition")
PRIMARY_FAMILY_SIZE = len(PRIMARY_ENDPOINTS)
def comparison_hierarchy() -> dict[str, object]:
    return {"primary_architectural": f"{PRIMARY_LEFT} vs {PRIMARY_RIGHT}", "full_model_reference": FULL_MODEL_REFERENCE,
            "practical_rehearsal_benchmark": REHEARSAL_BENCHMARK, "not_required_to_beat_replay_every_endpoint": True,
            "separate_axes": ("acquisition", "transfer", "composition", "retention/forgetting", "unknown/uncertain", "efficiency"),
            "co_primary_endpoints": PRIMARY_ENDPOINTS, "co_primary_family_size": PRIMARY_FAMILY_SIZE,
            "transfer_composition_separate_from_retention": True}
MIN_MEANINGFUL_EFFECT = 0.10; N_SEEDS = 5; ALPHA = 0.05; POWER = 0.80
EXPLORATORY = "exploratory"; SUPPORTS = "SUPPORTS-EXPLORATORY"; WEAKENS = "WEAKENS"
FALSIFIES = "FALSIFIES"; UNDERPOWERED = "UNDERPOWERED-INCONCLUSIVE"; PRIMARY_FAMILY_PROCEDURE = "paired_normal_approx+holm_p+bonferroni_simultaneous_ci"
def paired_differences(left: Sequence[float], right: Sequence[float]) -> list[float]:
    if len(left) != len(right) or not left: raise ValueError("paired comparison needs equal non-empty sequences")
    return [a - b for a, b in zip(left, right)]
def paired_variance(diffs: Sequence[float]) -> float:
    if len(diffs) < 2: raise ValueError("need >=2 paired seeds to estimate variance")
    return stdev(diffs) ** 2
def d_z(diffs: Sequence[float]) -> float:
    if len(diffs) < 2: raise ValueError("d_z needs >=2 paired seeds")
    sd = stdev(diffs); return fmean(diffs) / sd if sd > 0 else math.nan
def _z(p: float) -> float: return NormalDist().inv_cdf(p)
def required_paired_n(mme: float, sd_d: float, *, alpha_adj: float, power: float = POWER) -> float:
    if mme <= 0 or sd_d <= 0 or not 0 < alpha_adj < 1: return math.inf
    return (_z(1-alpha_adj/2) + _z(power)) ** 2 / (mme/sd_d) ** 2
def paired_power(mme: float, sd_d: float, n: int, *, alpha_adj: float) -> float:
    if sd_d <= 0 or n < 2 or not 0 < alpha_adj < 1: return float("nan")
    return NormalDist().cdf(math.sqrt(n)*(mme/sd_d) - _z(1-alpha_adj/2))
def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(pvalues, Mapping) or not pvalues: raise ValueError("non-empty p-value family required")
    for name,p in pvalues.items():
        if not isinstance(name,str) or not name.strip(): raise ValueError("endpoint names must be non-empty strings")
        _prob(p,f"p-value for {name!r}")
    items=sorted(pvalues.items(),key=lambda kv:kv[1]); m=len(items); out={}; running=0.0
    for i,(name,p) in enumerate(items): running=max(running,min(1.0,(m-i)*p)); out[name]=running
    return out
def alpha_adj_family(alpha: float, k_endpoints: int) -> float:
    if isinstance(alpha,bool) or not isinstance(alpha,(int,float)) or not math.isfinite(alpha) or not 0<alpha<1: raise ValueError("alpha must be in (0,1)")
    if type(k_endpoints) is not int or k_endpoints<1: raise ValueError("k_endpoints must be int >=1")
    return float(alpha)/k_endpoints
@dataclass(frozen=True)
class PairedEndpointEvidence:
    seed_ids: tuple[int,...]
    differences: tuple[float,...]
    mean_effect: float; p_value: float; adjusted_p_value: float
    direction: str; ci_low: float; ci_high: float
@dataclass(frozen=True)
class PairedPrimaryFamily:
    endpoint_names: tuple[str,...]
    endpoint_results: tuple[tuple[str,PairedEndpointEvidence],...]
    alpha: float = ALPHA
    procedure: str = PRIMARY_FAMILY_PROCEDURE
def _paired_summary(diffs: Sequence[float]) -> tuple[tuple[float,...],float,float,float,str]:
    if not isinstance(diffs,Sequence) or isinstance(diffs,(str,bytes)) or len(diffs)!=N_SEEDS: raise ValueError(f"exactly {N_SEEDS} paired seed differences required")
    if any(isinstance(d,bool) or not isinstance(d,(int,float)) or not math.isfinite(d) or not -1.0<=d<=1.0 for d in diffs): raise ValueError("paired accuracy differences must be finite and in [-1,1]")
    values=tuple(float(d) for d in diffs); mean=fmean(values); sd=stdev(values); se=sd/math.sqrt(N_SEEDS)
    p=min(1.0,max(0.0,2.0*(1.0-NormalDist().cdf(abs(mean/se))) if se>0 else (0.0 if mean else 1.0)))
    return values,mean,sd,p,"positive" if mean>0 else "negative" if mean<0 else "none"
def paired_primary_family(differences: Mapping[str,Mapping[int,float]]) -> PairedPrimaryFamily:
    """Compute the complete fixed paired transfer+composition family from seed-keyed evidence."""
    if not isinstance(differences,Mapping) or set(differences)!=set(PRIMARY_ENDPOINTS): raise ValueError(f"family must contain exactly {PRIMARY_ENDPOINTS!r}")
    if any(not isinstance(differences[n],Mapping) for n in PRIMARY_ENDPOINTS): raise ValueError("each endpoint must map seed IDs to paired differences")
    seed_sets=[set(differences[n]) for n in PRIMARY_ENDPOINTS]
    if len(seed_sets[0])!=N_SEEDS or seed_sets[0]!=seed_sets[1] or any(type(seed) is not int or seed<0 for seed in seed_sets[0]): raise ValueError("co-primary endpoints require the same five non-negative integer seed IDs")
    seeds=tuple(sorted(seed_sets[0])); summaries={n:_paired_summary(tuple(differences[n][seed] for seed in seeds)) for n in PRIMARY_ENDPOINTS}
    adjusted=holm_adjust({n:summaries[n][3] for n in PRIMARY_ENDPOINTS}); alpha_ci=alpha_adj_family(ALPHA,PRIMARY_FAMILY_SIZE); rows=[]
    for name in PRIMARY_ENDPOINTS:
        values,mean,sd,raw_p,direction=summaries[name]; half=_z(1.0-alpha_ci/2.0)*sd/math.sqrt(N_SEEDS) if sd>0 else 0.0
        rows.append((name,PairedEndpointEvidence(seeds,values,mean,raw_p,adjusted[name],direction,mean-half,mean+half)))
    return PairedPrimaryFamily(PRIMARY_ENDPOINTS,tuple(rows))
def _same_stat(actual: object, expected: float) -> bool:
    return not isinstance(actual,bool) and isinstance(actual,(int,float)) and math.isfinite(actual) and math.isclose(float(actual),expected,rel_tol=1e-12,abs_tol=1e-12)
def _validated_primary_family(family: PairedPrimaryFamily) -> dict[str,PairedEndpointEvidence]:
    if type(family) is not PairedPrimaryFamily or family.endpoint_names!=PRIMARY_ENDPOINTS: raise ValueError("complete co-primary transfer+composition family required")
    if family.alpha!=ALPHA or family.procedure!=PRIMARY_FAMILY_PROCEDURE: raise ValueError("unexpected co-primary statistical protocol")
    if type(family.endpoint_results) is not tuple or tuple(n for n,_ in family.endpoint_results)!=PRIMARY_ENDPOINTS: raise ValueError("co-primary results must be complete and ordered")
    supplied=dict(family.endpoint_results)
    if any(type(r) is not PairedEndpointEvidence or type(r.seed_ids) is not tuple or type(r.differences) is not tuple for r in supplied.values()): raise ValueError("immutable seed-keyed paired evidence required")
    if supplied[PRIMARY_ENDPOINTS[0]].seed_ids!=supplied[PRIMARY_ENDPOINTS[1]].seed_ids: raise ValueError("co-primary seed pairing differs")
    expected=dict(paired_primary_family({n:dict(zip(supplied[n].seed_ids,supplied[n].differences)) for n in PRIMARY_ENDPOINTS}).endpoint_results)
    for n in PRIMARY_ENDPOINTS:
        a,e=supplied[n],expected[n]
        if a.seed_ids!=e.seed_ids or a.direction!=e.direction or any(not _same_stat(getattr(a,f),getattr(e,f)) for f in ("mean_effect","p_value","adjusted_p_value","ci_low","ci_high")):
            raise ValueError("statistical family values do not match recomputation from paired data")
    return expected
def _mme_bound(result: PairedEndpointEvidence, mme: float) -> int:
    """Classify whether paired evidence clears, rules out, or leaves MME unresolved."""
    if result.adjusted_p_value <= ALPHA and result.direction == "positive" and result.ci_low > mme:
        return 1
    return -1 if result.ci_high < mme else 0


def classify_result(*, primary_family: PairedPrimaryFamily, guardrail_family: GuardrailFamily, mme: float,
                    leakage_clear: bool, negative_controls_flat: bool, not_compute_only: bool) -> str:
    if isinstance(mme,bool) or not isinstance(mme,(int,float)) or not math.isfinite(mme) or not MIN_MEANINGFUL_EFFECT<=mme<=1.0: raise ValueError("invalid MME")
    gates=(leakage_clear,negative_controls_flat,not_compute_only)
    if any(type(g) is not bool for g in gates): raise ValueError("classification gates must be explicit booleans")
    endpoints=_validated_primary_family(primary_family)
    guardrail_status,_=validate_guardrail_family(guardrail_family,endpoints[PRIMARY_ENDPOINTS[0]].seed_ids)
    if not leakage_clear or not negative_controls_flat: return FALSIFIES
    if any(r.adjusted_p_value<=ALPHA and r.direction=="negative" for r in endpoints.values()): return FALSIFIES
    if guardrail_status=="WEAKENS": return WEAKENS
    bounds=[_mme_bound(endpoints[n],float(mme)) for n in PRIMARY_ENDPOINTS]
    if all(b==1 for b in bounds) and guardrail_status=="PASS" and not_compute_only: return SUPPORTS
    return WEAKENS if any(b==-1 for b in bounds) else UNDERPOWERED
