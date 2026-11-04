"""Pure, no-dataset-generated rule ambiguity specification for Mentra preflight.

This file does not load weights, create samples or score any model.
The labels are candidate source rules, not hidden answers read from a checkpoint.
"""
from __future__ import annotations

from collections.abc import Mapping

ALPHABET = "abcdefghi"  # nine separate UTF-8 single-byte tokens
RING = ALPHABET
RULES = ("repeat2", "copy_back_once", "cycle3", "successor", "constant")


def candidates(prefix: str) -> dict[str, str]:
    """Next symbols implied by all compatible, defined source rules.

    `copy_back_once` is defined only for two unequal symbols: A B -> A.
    Consequently it cannot be discriminated from `repeat2` using that
    prefix and one next-token answer; this is intentional and reported.
    """
    if not prefix or any(x not in ALPHABET for x in prefix):
        return {}
    n = len(prefix)
    found: dict[str, str] = {}
    if len(set(prefix)) == 1:
        found["constant"] = prefix[-1]
    if n >= 2 and prefix[0] != prefix[1] and all(
        prefix[i] == prefix[i - 2] for i in range(2, n)
    ):
        found["repeat2"] = prefix[-2]
        if n == 2:
            found["copy_back_once"] = prefix[-2]
    if n >= 3 and len(set(prefix[:3])) == 3 and all(
        prefix[i] == prefix[i - 3] for i in range(3, n)
    ):
        found["cycle3"] = prefix[-3]
    def succ(c: str) -> str:
        return RING[(RING.index(c) + 1) % len(RING)]
    if n >= 2 and all(prefix[i] == succ(prefix[i - 1]) for i in range(1, n)):
        found["successor"] = succ(prefix[-1])
    return found


def audit(prefix: str, proposed_rule: str | None = None, target: str | None = None) -> dict:
    """Require either one prediction or unanimous predictions across all compatible rules.

    In the eventual generator, each candidate row must also have its claimed
    generating rule among the compatible rules and a matching target.
    """
    preds = candidates(prefix)
    agreed = set(preds.values())
    compatible = proposed_rule is None or proposed_rule in preds
    target_matches = target is None or (len(target) == 1 and agreed == {target})
    keep = bool(preds) and len(agreed) == 1 and compatible and target_matches
    return {
        "prefix": prefix,
        "rule_predictions": preds,
        "status": "KEPT" if keep else "DISCARDED",
        "reason": (
            "unambiguous" if keep else
            "no_consistent_rule" if not preds else
            "conflicting_next_tokens" if len(agreed) > 1 else
            "claimed_rule_incompatible" if not compatible else
            "target_does_not_match"
        ),
    }


def two_step_compose(prefix: str, first_rule: str, second_rule: str) -> str | None:
    """A ▷ B: apply A once to history, then B once to augmented history.

    The intermediate predicted symbol is NOT shown to the model. An evaluation
    input must specify the ordered pair separately; without conditioning this
    operation generally is not inferable from the prefix alone.
    """
    first = candidates(prefix).get(first_rule)
    if first is None:
        return None
    return candidates(prefix + first).get(second_rule)


if __name__ == "__main__":
    # Hand-authored fixed sanity cases only; this is NOT benchmark generation.
    from pprint import pprint
    for p in ("ac", "aba", "abca", "aaa", "ab", "abc", "aei"):
        pprint(audit(p), sort_dicts=False)
    print("T3 composition sanity:", "increment then cycle3 on 'ab' =>",
          two_step_compose("ab", "successor", "cycle3"))
