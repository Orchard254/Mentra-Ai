"""Frozen Mentra sequence-rule definitions: 5-byte ring, no benchmark side effects.

Importing this module does not create train/test data or access checkpoints.
The standalone --sanity checks formulas against generator output and audits
hand-crafted illustrative prefixes, not a benchmark split.
"""
from __future__ import annotations
import random
from collections.abc import Mapping, Sequence

ALPHABET = "abcde"
RING_SHUFFLE_SEED = 4100
_shuffled = list(ALPHABET)
random.Random(RING_SHUFFLE_SEED).shuffle(_shuffled)
RING = "".join(_shuffled)
assert RING == "badce" and set(RING) == set(ALPHABET)
RULES = ("constant", "repeat2", "cycle3", "successor",
         "interleave_successor_constant", "shifted_cycle3")
PERIOD = {"constant": 1, "repeat2": 2, "cycle3": 3,
          "successor": len(RING),
          "interleave_successor_constant": 2 * len(RING),
          "shifted_cycle3": 3 * len(RING)}
MIN_PREFIX_LENGTH = {rule: 2 * period for rule, period in PERIOD.items()}
MAX_TOTAL_TOKENS = 64


def successor(sym: str, steps: int = 1) -> str:
    if len(sym) != 1 or sym not in RING:
        raise ValueError("Expected one symbol from the fixed ring")
    return RING[(RING.index(sym) + steps) % len(RING)]


def generate(rule: str, symbols: str, length: int) -> str:
    """Generate raw one-byte sequence; no rule identifiers or cues in output."""
    if rule not in RULES or length < 1:
        raise ValueError("Unknown rule or invalid length")
    if any(ch not in ALPHABET for ch in symbols):
        raise ValueError("Only the five single-byte symbols are permitted")
    if rule == "constant":
        if len(symbols) != 1:
            raise ValueError("Constant needs one symbol")
        return symbols * length
    if rule == "repeat2":
        if len(symbols) != 2 or len(set(symbols)) != 2:
            raise ValueError("Repeat needs two distinct symbols")
        return "".join(symbols[t % 2] for t in range(length))
    if rule == "cycle3":
        if len(symbols) != 3 or len(set(symbols)) != 3:
            raise ValueError("Cycle needs three distinct symbols")
        return "".join(symbols[t % 3] for t in range(length))
    if rule == "successor":
        if len(symbols) != 1:
            raise ValueError("Successor needs one initial symbol")
        return "".join(successor(symbols, t) for t in range(length))
    if rule == "interleave_successor_constant":
        if len(symbols) != 2:
            raise ValueError("Interleave needs start and fixed symbol")
        start, fixed = symbols
        return "".join(successor(start, t // 2) if t % 2 == 0 else fixed
                       for t in range(length))
    if len(symbols) != 3 or len(set(symbols)) != 3:
        raise ValueError("Shifted cycle needs three distinct symbols")
    return "".join(successor(symbols[t % 3], t // 3) for t in range(length))


def next_candidates(prefix: str) -> dict[str, str]:
    """All compatible rule predictions, even under-two-period alternatives."""
    if not prefix or any(ch not in ALPHABET for ch in prefix):
        return {}
    n = len(prefix)
    out: dict[str, str] = {}
    if len(set(prefix)) == 1:
        out["constant"] = prefix[-1]
    if n >= 2 and prefix[0] != prefix[1] and all(
        prefix[t] == prefix[t % 2] for t in range(n)):
        out["repeat2"] = prefix[n % 2]
    if n >= 3 and len(set(prefix[:3])) == 3 and all(
        prefix[t] == prefix[t % 3] for t in range(n)):
        out["cycle3"] = prefix[n % 3]
    if n >= 2 and all(prefix[t] == successor(prefix[t-1]) for t in range(1,n)):
        out["successor"] = successor(prefix[-1])
    if n >= 3 and all(prefix[t] == prefix[1] for t in range(1,n,2)) and all(
        prefix[t] == successor(prefix[t-2]) for t in range(2,n,2)):
        out["interleave_successor_constant"] = (
            prefix[1] if n % 2 else successor(prefix[-2]))
    if n >= 3 and len(set(prefix[:3])) == 3 and all(
        prefix[t] == successor(prefix[t % 3], t // 3) for t in range(3,n)):
        out["shifted_cycle3"] = successor(prefix[n % 3], n // 3)
    return out


def audit(prefix: str, rule: str, expected: str | None = None) -> dict:
    """Accept only >=2 full periods and a unique implied next byte."""
    if rule not in RULES:
        raise ValueError(rule)
    candidates = next_candidates(prefix)
    answers = set(candidates.values())
    failures = []
    if rule not in candidates:
        failures.append("declared_rule_incompatible")
    if len(prefix) < MIN_PREFIX_LENGTH[rule]:
        failures.append("fewer_than_two_complete_periods")
    if len(answers) != 1:
        failures.append("conflicting_or_missing_next_token")
    if expected is not None and (len(expected) != 1 or expected not in answers):
        failures.append("expected_token_mismatch")
    if len(prefix) + 1 > MAX_TOTAL_TOKENS:
        failures.append("context_exceeded")
    return {"rule":rule,"prefix":prefix,"predictions":candidates,
            "decision":"KEPT" if not failures else "DISCARDED",
            "reasons":failures,
            "next_token":next(iter(answers)) if len(answers)==1 else None}


def validate_t1_split(train: Mapping[str, Sequence[Sequence[str]]],
                      test: Mapping[str, Sequence[Sequence[str]]]) -> None:
    """Held-out unordered symbol sets, with every test symbol in 2+ other contexts."""
    for rule, width in (("repeat2", 2), ("cycle3", 3)):
        train_sets = {tuple(sorted(row)) for row in train[rule]}
        test_sets = {tuple(sorted(row)) for row in test[rule]}
        if not train_sets or not test_sets or train_sets & test_sets:
            raise AssertionError("empty or overlapping T1 split")
        if any(len(row)!=width or len(set(row))!=width or not set(row)<=set(ALPHABET)
               for row in train_sets|test_sets):
            raise AssertionError("bad symbol set")
        for row in test_sets:
            for symbol in row:
                contexts={x for x in train_sets if symbol in x}
                if len(contexts)<2:
                    raise AssertionError(f"{rule} symbol {symbol!r} missing other contexts")


def generated_formula_checks() -> dict[str, str]:
    """Independently reconstruct the mathematical formulas and print generator output."""
    c1_symbols, c2_symbols = "be", "ace"
    c1 = generate("interleave_successor_constant",c1_symbols,40)
    c2 = generate("shifted_cycle3",c2_symbols,45)
    expected1 = "".join(RING[(RING.index("b")+k)%5] if t%2==0 else "e"
                        for t in range(40) for k in [t//2])
    expected2 = "".join(RING[(RING.index(c2_symbols[j])+k)%5]
                        for t in range(45) for k,j in [(t//3,t%3)])
    assert c1==expected1 and c2==expected2
    assert audit(c1[:20],"interleave_successor_constant",c1[20])["decision"]=="KEPT"
    assert audit(c2[:30],"shifted_cycle3",c2[30])["decision"]=="KEPT"
    return {"C1":c1,"C2":c2}


def sanity_only() -> None:
    print("ALPHABET",ALPHABET,"RING", " -> ".join(RING+RING[:1]))
    print("PERIOD",PERIOD,"MIN_PREFIX_LENGTH",MIN_PREFIX_LENGTH)
    for label, sequence in generated_formula_checks().items():
        print(label,"GENERATED",sequence,"VERIFIED_FORMULA",True)
    cases=[
        ("aa", "constant", "a"),
        ("baba", "repeat2", "b"),
        ("aceace", "cycle3", "a"),
        (generate("successor","b",10),"successor","b"),
        (generate("interleave_successor_constant","be",20),"interleave_successor_constant",generate("interleave_successor_constant","be",21)[-1]),
        (generate("shifted_cycle3","ace",30),"shifted_cycle3",generate("shifted_cycle3","ace",31)[-1]),
        ("aei", "cycle3", "a"),
        ("ace", "cycle3", "a"),
        (generate("successor","b",5), "successor",generate("successor","b",6)[-1]),
        (generate("shifted_cycle3","ace",15), "shifted_cycle3",generate("shifted_cycle3","ace",16)[-1]),
    ]
    tally={"KEPT":0,"DISCARDED":0}
    for prefix,rule,next_char in cases:
        outcome=audit(prefix,rule,next_char)
        tally[outcome["decision"]]+=1
        print(outcome["decision"],rule,repr(prefix),"candidates",outcome["predictions"],"reasons",outcome["reasons"])
    print("SANITY_ONLY_COUNTS",tally)

if __name__ == "__main__":
    sanity_only()
