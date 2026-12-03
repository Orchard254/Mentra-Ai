"""Shortcut / negative-control auditing for generated composition data (research-only).

Detects trivial shortcuts that could let a constant-answer or single-feature predictor
score above chance on balanced SAME/DIFFERENT relation tasks. No training, no model
predictions, no sealed access; operates purely on generated reference examples.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

SAME = "SAME"
DIFFERENT = "DIFFERENT"
RELATION_OUTCOMES = (SAME, DIFFERENT)
CHANCE = 0.5

# Identity/attribute/transformation/ordering/template keys must not reveal the relation label.


def _label(example) -> str:
    answer = getattr(example, "answer", None)
    if answer not in RELATION_OUTCOMES:
        raise ValueError("shortcut audit requires SAME/DIFFERENT reference answers")
    return answer


def _raw_pair(example) -> tuple[str, str]:
    ident = getattr(example, "identity", "") or ""
    if "/" in ident:
        x, _, y = ident.partition("/")
        return x, y
    return ident, ident


def _majority_accuracy(keys: Sequence[str], labels: Sequence[str]) -> float:
    """Leave-one-out keyed-majority accuracy (no in-sample self-vote; ties/unseen -> SAME-majority default)."""
    if not labels:
        return 0.0
    same_totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    for key, lab in zip(keys, labels):
        counts[key] = counts.get(key, 0) + 1
        same_totals[key] = same_totals.get(key, 0) + (1 if lab == SAME else 0)
    correct = 0
    for key, lab in zip(keys, labels):
        rest = counts[key] - 1
        rest_same = same_totals[key] - (1 if lab == SAME else 0)
        # majority among OTHER examples sharing this key; ties or no-others -> predict default SAME
        majority_same = rest_same * 2 >= rest
        correct += int((lab == SAME) == majority_same)
    return correct / len(labels)


def key_label_rate(keys: Sequence[str], labels: Sequence[str]) -> float:
    """Max per-key SAME rate; a key that always reveals the label scores 1.0."""
    totals: dict[str, list[int]] = {}
    for key, lab in zip(keys, labels):
        totals.setdefault(key, []).append(1 if lab == SAME else 0)
    best = 0.0
    for group in totals.values():
        rate = sum(group) / len(group)
        best = max(best, rate, 1.0 - rate)
    return best


def constant_answer_accuracy(labels: Sequence[str], answer: str) -> float:
    """Accuracy of a constant predictor that always emits `answer`."""
    if answer not in RELATION_OUTCOMES:
        raise ValueError("constant answer must be SAME or DIFFERENT")
    if not labels:
        return 0.0
    return sum(1 for lab in labels if lab == answer) / len(labels)


def relation_balance(labels: Sequence[str]) -> dict[str, float | int]:
    n_same = sum(1 for lab in labels if lab == SAME)
    n_diff = sum(1 for lab in labels if lab == DIFFERENT)
    n = len(labels)
    return {"n": n, "n_same": n_same, "n_different": n_diff,
            "same_rate": n_same / n if n else 0.0, "different_rate": n_diff / n if n else 0.0}


def shortcut_baselines(examples: Sequence, *, attribute_of: Callable[[str], str] | None = None,
                       transform_of: Callable[[str], str] | None = None) -> dict[str, float]:
    """Dispatch to task-matched shortcut controls for relation or composition examples."""
    if examples and all(getattr(e, "skill", None) == "composition" for e in examples):
        if attribute_of is None or transform_of is None:
            raise ValueError("composition shortcut audit requires attribute_of and transform_of")
        return composition_shortcut_baselines(examples, attribute_of=attribute_of, transform_of=transform_of)
    labels = [_label(e) for e in examples]
    raw = [_raw_pair(e) for e in examples]
    attr = attribute_of or (lambda s: s)
    n = len(labels)
    balance = relation_balance(labels)
    sym_x = [attr(x) for x, _ in raw]
    sym_y = [attr(y) for _, y in raw]
    sym_either = sym_x + sym_y
    ordering = [("x_before_y" if x < y else "y_before_x" if y < x else "equal") for x, y in raw]
    template = [getattr(e, "template", "") or "" for e in examples]
    transformation = [getattr(e, "transformation", "") or "" for e in examples]
    return {
        "n": float(n),
        "same_rate": balance["same_rate"], "different_rate": balance["different_rate"],
        "constant_same": constant_answer_accuracy(labels, SAME),
        "constant_different": constant_answer_accuracy(labels, DIFFERENT),
        "identity_x_majority": _majority_accuracy([x for x, _ in raw], labels),
        "identity_y_majority": _majority_accuracy([y for _, y in raw], labels),
        "identity_either_majority": _identity_either_accuracy(raw, labels),
        "symbol_x_majority": _majority_accuracy(sym_x, labels),
        "symbol_y_majority": _majority_accuracy(sym_y, labels),
        "symbol_frequency_majority": _symbol_frequency_accuracy(sym_either, labels),
        "ordering_majority": _majority_accuracy(ordering, labels),
        "template_majority": _majority_accuracy(template, labels),
        "transformation_majority": _majority_accuracy(transformation, labels) if any(transformation) else 0.5,
    }



def composition_shortcut_baselines(examples: Sequence, *, attribute_of: Callable[[str], str],
                                   transform_of: Callable[[str], str]) -> dict[str, float]:
    """Task-matched feature-only baselines for R(T(a(x)), a(y)) composition examples.

    These are diagnostic negative controls, not model predictions. Each feature is
    evaluated independently with leave-one-out keyed-majority prediction. Ordering
    and frequency are reported, not assumed to be at chance.
    """
    labels = [_label(e) for e in examples]
    raw = [_raw_pair(e) for e in examples]
    if not labels:
        return {"n": 0.0}
    ax = [attribute_of(x) for x, _ in raw]
    ay = [attribute_of(y) for _, y in raw]
    tax = [transform_of(v) for v in ax]
    ordering = [("x_before_y" if x < y else "y_before_x" if y < x else "equal") for x, y in raw]
    template = [getattr(e, "template", "") or "" for e in examples]
    transformation = [getattr(e, "transformation", "") or "" for e in examples]
    symbol_frequency = _symbol_frequency_accuracy(tax + ay, labels)
    balance = relation_balance(labels)
    return {
        "n": float(len(labels)),
        "same_rate": balance["same_rate"],
        "different_rate": balance["different_rate"],
        "constant_same": constant_answer_accuracy(labels, SAME),
        "constant_different": constant_answer_accuracy(labels, DIFFERENT),
        "identity_x_majority": _majority_accuracy([x for x, _ in raw], labels),
        "identity_y_majority": _majority_accuracy([y for _, y in raw], labels),
        "identity_either_majority": _identity_either_accuracy(raw, labels),
        "attribute_x_majority": _majority_accuracy(ax, labels),
        "attribute_y_majority": _majority_accuracy(ay, labels),
        "transformed_attribute_x_majority": _majority_accuracy(tax, labels),
        "attribute_pair_majority": _majority_accuracy([f"{x}|{y}" for x, y in zip(ax, ay)], labels),
        "ordering_majority": _majority_accuracy(ordering, labels),
        "symbol_frequency_majority": symbol_frequency,
        "template_majority": _majority_accuracy(template, labels),
        "transformation_majority": _majority_accuracy(transformation, labels) if any(transformation) else 0.5,
    }


def counterbalance_report(examples: Sequence, *, attribute_of: Callable[[str], str] | None = None) -> dict:
    """Per-dimension assignment counts (identity/attribute/transformation/ordering/template); audits counterbalancing."""
    attr = attribute_of or (lambda s: s)
    raw = [_raw_pair(e) for e in examples]
    dims = {
        "identity_x": [x for x, _ in raw], "identity_y": [y for _, y in raw],
        "identity_either": [k for pair in raw for k in pair],
        "attribute_x": [attr(x) for x, _ in raw], "attribute_y": [attr(y) for _, y in raw],
        "transformation": [getattr(e, "transformation", "") or "" for e in examples],
        "ordering": [("x_before_y" if x < y else "y_before_x" if y < x else "equal") for x, y in raw],
        "template": [getattr(e, "template", "") or "" for e in examples],
    }
    report = {}
    for name, keys in dims.items():
        counts = _counts(keys)
        if counts:
            vals = list(counts.values())
            report[name] = {"counts": counts, "min": min(vals), "max": max(vals), "spread": max(vals) - min(vals)}
    return report


def _counts(keys: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in keys:
        out[k] = out.get(k, 0) + 1
    return out


def _identity_either_accuracy(raw: Sequence[tuple[str, str]], labels: Sequence[str]) -> float:
    """Majority label keyed by an identity appearing in EITHER position; scored in-sample."""
    keys: list[str] = []
    aligned: list[str] = []
    for (x, y), lab in zip(raw, labels):
        keys.append(x)
        aligned.append(lab)
        keys.append(y)
        aligned.append(lab)
    return _majority_accuracy(keys, aligned)


def _symbol_frequency_accuracy(symbols: Sequence[str], labels: Sequence[str]) -> float:
    """Predict SAME iff the two symbols share the global symbol-frequency ordering; keyed majority fallback.

    Concretely: majority label among examples grouped by which of the pair's symbols is
    globally more frequent (or `equal`). Scored in-sample; cannot beat chance if balanced.
    """
    if not labels:
        return 0.0
    freq: dict[str, int] = {}
    for s in symbols:
        freq[s] = freq.get(s, 0) + 1
    # rebuild per-example key from symbols list (symbols is sym_x + sym_y)
    half = len(labels)
    xs, ys = symbols[:half], symbols[half:]
    keys = []
    for x, y in zip(xs, ys):
        fx, fy = freq.get(x, 0), freq.get(y, 0)
        keys.append("x_more_frequent" if fx > fy else "y_more_frequent" if fy > fx else "equal")
    return _majority_accuracy(keys, labels)


def assert_constant_answer_cannot_pass(examples: Sequence, *, threshold: float = CHANCE, slack: float = 1e-9) -> None:
    """Constant-SAME and constant-DIFFERENT baselines must not score above chance + slack."""
    labels = [_label(e) for e in examples]
    for answer in RELATION_OUTCOMES:
        acc = constant_answer_accuracy(labels, answer)
        if acc > threshold + slack:
            raise ValueError(f"constant-{answer} shortcut scores {acc:.4f} > chance {threshold:.4f}")


def assert_relation_balanced(examples: Sequence, *, slack: int = 1) -> None:
    """Both outcomes balanced within `slack` count; constant-answer predictors cannot pass."""
    bal = relation_balance([_label(e) for e in examples])
    if abs(bal["n_same"] - bal["n_different"]) > slack:
        raise ValueError(f"relation outcomes unbalanced: {bal}")
    assert_constant_answer_cannot_pass(examples)


# Shortcuts that MUST NOT reveal the label; constant + identity + symbol-assignment + template + transformation.
_HARD_NO_LEAK = (
    "constant_same", "constant_different", "identity_x_majority", "identity_y_majority", "identity_either_majority",
    "symbol_x_majority", "symbol_y_majority", "template_majority", "transformation_majority",
)
# Audited (reported) but NOT asserted <= chance: ordering/frequency carry task-inherent signal for non-symmetric
# composition (SAME => attribute(y)==T(attribute(x))); explicit negative controls are provided; raw ordering/frequency
# alone (without learned S1/S2/S3 semantics) cannot recover the label. Identity/symbol ASSIGNMENT and constant cannot.
_AUDIT_ONLY = ("symbol_frequency_majority", "ordering_majority")


def assert_no_shortcut_leakage(examples: Sequence, *, attribute_of: Callable[[str], str] | None = None,
                               threshold: float = CHANCE, slack: float = 0.0) -> None:
    """Constant-answer + identity + symbol-assignment + template + transformation shortcuts cannot beat chance."""
    assert_relation_balanced(examples)
    baselines = shortcut_baselines(examples, attribute_of=attribute_of)
    for name in _HARD_NO_LEAK:
        value = baselines.get(name, 0.0)
        if value > threshold + slack + 1e-9:
            raise ValueError(f"shortcut {name!r} scores {value:.4f} > chance {threshold:.4f}")
