"""Calibration fitting and selective-prediction metrics for compositional memory."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

CALIBRATION_SPLIT = "calibration"
KNOWN = "KNOWN"
UNFAMILIAR = "UNFAMILIAR"


def _prob(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite probability")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0,1]")
    return float(value)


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
    calibration = set(calibration_identities)
    training = set(training_identities)
    evaluation = set(eval_identities)
    if calibration & (training | evaluation) or training & evaluation:
        raise ValueError("leakage in calibration: identities overlap across calibration, training and evaluation")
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
    if split != CALIBRATION_SPLIT:
        raise ValueError("calibration must be fit only on the separate `calibration` split")
    cal_ids = set(calibration_identities)
    assert_calibration_isolation(cal_ids, training_identities, eval_identities)
    if kind not in ("knownness", "answer"):
        raise ValueError("kind must be 'knownness' or 'answer'")
    if type(n_bins) is not int or n_bins < 1 or not examples:
        raise ValueError("need examples and integer n_bins>=1")
    checked: list[tuple[float, int]] = []
    for e in examples:
        if not isinstance(e, CalibrationExample) or e.identity not in cal_ids:
            raise ValueError("calibration example identity must be in `calibration` split")
        if type(e.known) is not bool or type(e.answered) is not bool:
            raise ValueError("known/answered flags must be boolean")
        conf = _prob(e.confidence, "confidence")
        if type(e.label) is not int or e.label not in (0, 1):
            raise ValueError("calibration label must be integer 0/1")
        if kind == "knownness" and e.label != int(e.known):
            raise ValueError("knownness label must match known flag")
        if kind == "answer" and (not e.known or not e.answered):
            raise ValueError("answer calibration requires answered-known examples")
        checked.append((conf, e.label))
    labels = {lab for _, lab in checked}
    if kind == "knownness" and {e.known for e in examples} != {False, True}:
        raise ValueError("knownness calibration needs both known + unfamiliar examples")
    if labels != {0, 1}:
        raise ValueError(f"{kind} calibration needs both label classes {{0,1}}")
    edges, values, base = _binned(checked, n_bins)
    return Calibrator(kind, split, n_bins, edges, values, base)
def apply_calibrator(calibrator: Calibrator, confidence: float) -> float:
    p = _prob(confidence, "confidence")
    return calibrator.bin_values[min(int(p * calibrator.n_bins), calibrator.n_bins - 1)]
def _checked_pairs(pairs: Sequence[tuple[float, int]]) -> list[tuple[float, int]]:
    if not pairs:
        raise ValueError("no pairs")
    out = []
    for conf, label in pairs:
        if type(label) is not int or label not in (0, 1):
            raise ValueError("label must be integer 0/1 (not bool)")
        out.append((_prob(conf, "confidence"), label))
    return out
def calibration_metrics(pairs: Sequence[tuple[float, int]], n_bins: int = 10) -> dict[str, float]:
    checked = _checked_pairs(pairs)
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be integer >=1")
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
    if thresholds is None:
        thresholds = sorted({0.0, 1.0, *(c for c, _ in checked)})
    rows = []
    for t in thresholds:
        thr = _prob(t, "threshold")
        answered = [lab for c, lab in checked if c >= thr]
        acc = sum(answered) / len(answered) if answered else math.nan
        rows.append({"threshold": thr, "answered": float(len(answered)), "coverage": len(answered) / n,
                     "selective_accuracy": acc, "selective_risk": (1.0 - acc) if answered else math.nan, "overall_risk": overall_risk})
    return rows
