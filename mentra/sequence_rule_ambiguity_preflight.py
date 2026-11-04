"""Prospective Mentra sequence-rule definitions and ambiguity guards.

PRE-FLIGHT ONLY. This module does not generate benchmark datasets, load model
weights, score predictions, or train models. --sanity checks solely fixed
hand-authored examples illustrating the announced rule semantics.

Candidate predictions are enumerated over all *compatible* source families,
even when a competitor itself has not yet shown two full periods. This
prevents understating ambiguity from underdetermined hypotheses.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

ALPHABET = "abcdefghi"  # each a single ASCII byte, identical token ID
RING = "badfhgice"      # one fixed permutation; seed 4100 applied to alphabet
assert len(ALPHABET) == len(RING) == 9 and set(ALPHABET) == set(RING)

BASE_RULES = ("constant", "repeat2", "cycle3", "successor")
COMPOSITES = ("interleave_successor_constant", "shifted_cycle3")
RULES = BASE_RULES + COMPOSITES
PERIOD = {
    "constant": 1,
    "repeat2": 2,
    "cycle3": 3,
    "successor": 9,
    "interleave_successor_constant": 18,
    "shifted_cycle3": 27,
}
MIN_PREFIX_LENGTH = {rule: 2 * period for rule, period in PERIOD.items()}


def successor(symbol: str, steps: int = 1) -> str:
    """Advance on the single declared nine-symbol ring, not alphabet order."""
    if len(symbol) != 1 or symbol not in RING:
        raise ValueError("symbol outside ring")
    return RING[(RING.index(symbol) + steps) % len(RING)]


def next_candidates(prefix: str) -> dict[str, str]:
    """Every rule-compatible next symbol, without choosing the generator label.

    These are mathematical predictions from a prefix, not model predictions.
    A candidate can be compatible even if its family lacks two full periods;
    that family must still participate in the ambiguity comparison.
    """
    if not prefix or any(c not in ALPHABET for c in prefix):
        return {}
    n = len(prefix)
    predicted: dict[str, str] = {}
    if len(set(prefix)) == 1:
        predicted["constant"] = prefix[-1]
    if n >= 2 and prefix[0] != prefix[1] and all(
        prefix[i] == prefix[i % 2] for i in range(2, n)
    ):
        predicted["repeat2"] = prefix[n % 2]
    if n >= 3 and len(set(prefix[:3])) == 3 and all(
        prefix[i] == prefix[i % 3] for i in range(3, n)
    ):
        predicted["cycle3"] = prefix[n % 3]
    if n >= 2 and all(
        prefix[i] == successor(prefix[i - 1]) for i in range(1, n)
    ):
        predicted["successor"] = successor(prefix[-1])
    # Composite 1: even indices follow successor, odd indices are fixed.
    # The phase is defined relative to the beginning of the observed prefix.
    if n >= 3 and all(prefix[i] == prefix[1] for i in range(1, n, 2)) and all(
        prefix[i] == successor(prefix[i - 2]) for i in range(2, n, 2)
    ):
        predicted["interleave_successor_constant"] = (
            prefix[1] if n % 2 else successor(prefix[-2])
        )
    # Composite 2: A B C, succ(A) succ(B) succ(C), succ^2(A) ...
    if n >= 3 and len(set(prefix[:3])) == 3 and all(
        prefix[i] == successor(prefix[i % 3], i // 3)
        for i in range(3, n)
    ):
        predicted["shifted_cycle3"] = successor(prefix[n % 3], n // 3)
    return predicted


def audit(prefix: str, declared_rule: str, expected: str | None = None) -> dict:
    """Validate unambiguous next-byte ground truth and >=2 complete periods.

    No hidden rule identifier is presented to the trained model; declared_rule
    exists only in generator metadata. Exactly one compatible rule OR all
    compatible rules agreeing is permitted. Candidate rules with fewer than
    their own two periods still count toward ambiguity.
    """
    if declared_rule not in RULES:
        raise ValueError("Unknown declared generator family")
    candidates = next_candidates(prefix)
    answers = set(candidates.values())
    violations = []
    if declared_rule not in candidates:
        violations.append("declared_rule_incompatible")
    if len(prefix) < MIN_PREFIX_LENGTH[declared_rule]:
        violations.append("fewer_than_two_complete_periods")
    if len(answers) != 1:
        violations.append("conflicting_compatible_rule_predictions")
    if expected is not None and (len(expected) != 1 or expected not in answers):
        violations.append("target_mismatch")
    if len(prefix) + 1 > 64:
        violations.append("exceeds_64_tokens_including_answer")
    reason = violations[0] if violations else "kept"
    return {
        "prefix": prefix,
        "declared_rule": declared_rule,
        "period": PERIOD[declared_rule],
        "required_two_period_prefix_length": MIN_PREFIX_LENGTH[declared_rule],
        "candidates": candidates,
        "answer_if_unambiguous": next(iter(answers)) if len(answers) == 1 else None,
        "decision": "KEPT" if reason == "kept" else "DISCARDED",
        "reason": reason,
        "all_rejection_reasons": violations,
    }


def interleave_successor_constant(start: str, fixed: str, length: int) -> str:
    """Composite C1. t=2k: successor^k(start); t=2k+1: fixed."""
    if start not in RING or fixed not in RING:
        raise ValueError("Symbols must belong to ring")
    if length < 1:
        raise ValueError("Positive length required")
    return "".join(successor(start, t // 2) if t % 2 == 0 else fixed
                   for t in range(length))


def shifted_cycle3(first_three: str, length: int) -> str:
    """Composite C2. t=3k+j: successor^k(first_three[j]), j in {0,1,2}."""
    if len(first_three) != 3 or len(set(first_three)) != 3 or any(
        char not in RING for char in first_three
    ):
        raise ValueError("Need 3 distinct ring symbols")
    if length < 1:
        raise ValueError("Positive length required")
    return "".join(successor(first_three[t % 3], t // 3)
                   for t in range(length))


def verify_t1_context_split(
    train_combos: Mapping[str, Sequence[Sequence[str]]],
    test_combos: Mapping[str, Sequence[Sequence[str]]],
) -> None:
    """Future split guard; never called during preflight or preview.

    Pairs/triples are represented by sorted distinct symbol tuples. Requires
    disjoint combinations and each held-out symbol to appear in >=2 *other*
    combinations for the same rule in training, independent of token presence.
    Constant has no meaningful pair/triple split, and successor with two full
    nine-symbol periods necessarily traverses all nine fixed ring transitions:
    those rules cannot satisfy T1's *new pair/triple* interpretation.
    """
    for rule in ("repeat2", "cycle3"):
        tr = {tuple(sorted(row)) for row in train_combos.get(rule, ())}
        te = {tuple(sorted(row)) for row in test_combos.get(rule, ())}
        expected_width = 2 if rule == "repeat2" else 3
        if not tr or not te:
            raise ValueError(f"{rule}: training and test combos required")
        if any(len(x) != expected_width or len(set(x)) != len(x)
               or any(sym not in ALPHABET for sym in x) for x in tr | te):
            raise ValueError(f"{rule}: invalid pair/triple")
        if tr & te:
            raise ValueError(f"{rule}: held-out combination present in training")
        for combo in te:
            for sym in combo:
                contexts = {row for row in tr if sym in row and row != combo}
                if len(contexts) < 2:
                    raise ValueError(f"{rule}: symbol {sym!r} lacks two other training contexts")
    # Historical natural-language and V0.36 word exposure is separate; it is
    # not evidence of exposure to a held-out synthetic generating rule.


def handwritten_sanity_cases() -> list[tuple[str, str, str]]:
    """Fixed explanatory examples only; NOT benchmark samples."""
    return [
        ("aaaa", "constant", "a"),
        ("baba", "repeat2", "b"),
        ("aeiaei", "cycle3", "a"),
        ("badfhgicebadfhgice", "successor", "b"),
        (interleave_successor_constant("b", "e", 36), "interleave_successor_constant", "b"),
        (shifted_cycle3("aei", 54), "shifted_cycle3", "a"),
        ("aei", "cycle3", "a"),  # one-period cycle3 also matches an underdetermined shift
        ("ba", "repeat2", "b"),  # repeat disagrees with ring successor
        (RING, "successor", "b"),  # one period of successor
        (interleave_successor_constant("b", "e", 18), "interleave_successor_constant", "b"),
        (shifted_cycle3("aei", 27), "shifted_cycle3", "a"),
    ]


if __name__ == "__main__":
    print("Preflight sanity only; no dataset generation, model loading or evaluation")
    print("SINGLE_BYTE_ALPHABET", ALPHABET)
    print("SHUFFLED_SUCCESSOR_RING", " -> ".join(RING + RING[:1]))
    print("PERIODS", PERIOD)
    counts = {"KEPT": 0, "DISCARDED": 0}
    for prefix, rule, expected in handwritten_sanity_cases():
        r = audit(prefix, rule, expected)
        counts[r["decision"]] += 1
        print(f"{r['decision']:<9} {rule:<32} {prefix!r:<70} ",
              f"candidates={r['candidates']} reasons={r['all_rejection_reasons']}")
    print("SANITY_ONLY_COUNTS", counts)
