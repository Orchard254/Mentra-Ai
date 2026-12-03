"""Paired seed-level non-inferiority evidence for continual-memory guardrails."""
from __future__ import annotations
import math
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev
from typing import Mapping

N_SEEDS = 5
ALPHA = 0.05
NON_INFERIORITY_MARGIN = 0.02
ENDPOINTS = ("retention", "acquisition")
PROCEDURE = "paired_normal_approx+bonferroni_simultaneous_ci"

@dataclass(frozen=True)
class GuardrailEvidence:
    seed_ids: tuple[int, ...]
    differences: tuple[float, ...]
    mean_difference: float
    ci_low: float
    ci_high: float
    margin: float = NON_INFERIORITY_MARGIN

@dataclass(frozen=True)
class GuardrailFamily:
    endpoint_names: tuple[str, ...]
    endpoint_results: tuple[tuple[str, GuardrailEvidence], ...]
    alpha: float = ALPHA
    procedure: str = PROCEDURE

def _summary(values: tuple[float, ...], seeds: tuple[int, ...]) -> GuardrailEvidence:
    if len(values) != N_SEEDS or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("guardrail requires five finite paired loss differences")
    values = tuple(float(v) for v in values)
    mean = fmean(values)
    critical = NormalDist().inv_cdf(1.0 - (ALPHA / len(ENDPOINTS)) / 2.0)
    half = critical * stdev(values) / math.sqrt(N_SEEDS)
    return GuardrailEvidence(seeds, values, mean, mean-half, mean+half)

def paired_guardrail_family(differences: Mapping[str, Mapping[int, float]]) -> GuardrailFamily:
    """Build fixed retention/acquisition family from candidate-minus-comparator loss deltas.

    Each value is the per-seed difference between conditions' loss changes (after minus
    before). Negative values favour the candidate; values are not pass/fail declarations.
    """
    if not isinstance(differences, Mapping) or set(differences) != set(ENDPOINTS):
        raise ValueError(f"guardrail family must contain exactly {ENDPOINTS!r}")
    if any(not isinstance(differences[n], Mapping) for n in ENDPOINTS):
        raise ValueError("each guardrail endpoint must map seed IDs to differences")
    seed_sets = [set(differences[n]) for n in ENDPOINTS]
    seeds_set = seed_sets[0]
    if len(seeds_set) != N_SEEDS or seeds_set != seed_sets[1] or any(type(s) is not int or s < 0 for s in seeds_set):
        raise ValueError("guardrails require the same five non-negative integer seed IDs")
    seeds = tuple(sorted(seeds_set))
    return GuardrailFamily(ENDPOINTS, tuple(
        (n, _summary(tuple(differences[n][seed] for seed in seeds), seeds)) for n in ENDPOINTS
    ))

def macro_averaged_retention(per_stage_differences: Mapping[int, list[float] | tuple[float, ...]]) -> dict[int, float]:
    """Macro-averaged multi-stage retention: per-seed mean over retention stages.

    Each seed maps to its per-stage paired retention loss-change differences
    ((candidate after - before) - (reference after - before)); the per-seed
    retention scalar is the UNWEIGHTED MEAN over retention stages (macro, not
    per-token micro). Retention-stage set + stage weighting is an unresolved
    design decision; per-stage raw evidence is retained by callers.
    """
    out: dict[int, float] = {}
    for seed, diffs in per_stage_differences.items():
        if type(seed) is not int or seed < 0:
            raise ValueError("retention seed IDs must be non-negative integers")
        values = [d for d in diffs]
        if not values or any(isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) for d in values):
            raise ValueError("retention needs at least one finite per-stage difference per seed")
        out[seed] = sum(float(d) for d in values) / len(values)
    if len(out) != N_SEEDS:
        raise ValueError(f"macro retention needs exactly {N_SEEDS} paired seeds")
    return out


def validate_guardrail_family(family: GuardrailFamily, expected_seed_ids: tuple[int, ...]) -> tuple[str, dict[str, GuardrailEvidence]]:
    """Recompute intervals and return PASS, WEAKENS or INCONCLUSIVE."""
    if (type(family) is not GuardrailFamily or family.endpoint_names != ENDPOINTS or
        family.alpha != ALPHA or family.procedure != PROCEDURE or type(family.endpoint_results) is not tuple or
        tuple(n for n, _ in family.endpoint_results) != ENDPOINTS):
        raise ValueError("complete prespecified retention/acquisition family required")
    supplied = dict(family.endpoint_results)
    if any(type(r) is not GuardrailEvidence or type(r.seed_ids) is not tuple or type(r.differences) is not tuple for r in supplied.values()):
        raise ValueError("immutable seed-keyed guardrail evidence required")
    if any(supplied[n].seed_ids != expected_seed_ids for n in ENDPOINTS):
        raise ValueError("guardrail and primary endpoints must use identical paired seeds")
    expected = dict(paired_guardrail_family({
        n: dict(zip(supplied[n].seed_ids, supplied[n].differences)) for n in ENDPOINTS
    }).endpoint_results)
    for n in ENDPOINTS:
        actual, recomputed = supplied[n], expected[n]
        if actual.margin != NON_INFERIORITY_MARGIN or any(
            not math.isclose(getattr(actual, field), getattr(recomputed, field), rel_tol=1e-12, abs_tol=1e-12)
            for field in ("mean_difference", "ci_low", "ci_high")
        ):
            raise ValueError("guardrail statistics do not match recomputation from paired data")
    if all(expected[n].ci_high <= NON_INFERIORITY_MARGIN for n in ENDPOINTS):
        return "PASS", expected
    if any(expected[n].ci_low > NON_INFERIORITY_MARGIN for n in ENDPOINTS):
        return "WEAKENS", expected
    return "INCONCLUSIVE", expected
