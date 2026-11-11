"""V55 DEV: cheap V54 fast path, paid original-claim corroboration on conflict.

Threat model: at most one corrupted original or V54 challenge bit, and all
fallback oracle replies correct. Not a Byzantine fault tolerant verifier.
"""
from __future__ import annotations
from dataclasses import dataclass
from .distinct_cycle_v54 import distinct_verified_discover, plan_distinct_cycle_queries, CyclePlanError


class FallbackRequired(ValueError):
    """Caller must obtain two NEW paid replies per initial verifier claim."""
    pass


class FallbackRefused(ValueError):
    pass


@dataclass(frozen=True)
class FallbackPlan:
    requests: tuple
    required_new_bits: int


def fallback_plan(feedback):
    if not isinstance(feedback, (tuple, list)) or not feedback:
        raise FallbackRefused('BAD_OR_EMPTY_INITIAL_FEEDBACK')
    req = []
    for record in feedback:
        if not isinstance(record, (tuple, list)) or len(record) != 4:
            raise FallbackRefused('BAD_ORIGINAL_RECORD')
        a, b, j, e = record
        if (not isinstance(a, (tuple, list)) or not isinstance(b, (tuple, list))
                or type(j) is not int or j not in range(4)
                or type(e) is not int or e not in (0, 1)):
            raise FallbackRefused('BAD_ORIGINAL_RECORD')
        req.append((tuple(a), tuple(b), j))
    return FallbackPlan(tuple(req), 2*len(req))


def repair_original(feedback, repeats):
    plan = fallback_plan(feedback)
    if type(repeats) is not dict or set(repeats) != set(range(len(feedback))):
        raise FallbackRefused('MISSING_OR_EXTRA_PAID_CONFIRMATIONS')
    fixed = []
    repaired = []
    for i, (a, b, j, old) in enumerate(feedback):
        two = repeats[i]
        if (not isinstance(two, (tuple, list)) or len(two) != 2
                or any(type(x) is not int or x not in (0, 1) for x in two)):
            raise FallbackRefused('MALFORMED_CONFIRMATIONS')
        if two[0] != two[1]:
            raise FallbackRefused('CONFIRMATIONS_DISAGREE')
        new = two[0]
        if old != new:
            repaired.append(i)
        fixed.append((tuple(a), tuple(b), j, new))
    return tuple(fixed), tuple(repaired)


def adaptive_discover(transitions, feedback, extra_answers, *, fallback_replies=None):
    """Return V51 symbolic parser and cost accounting; no oracle calls inside.

    Try V54 first. On evidence contradiction or identifiability failure only,
    require caller to obtain new paid responses; discard V54 challenges and
    discover again using corrected original verifier claims. Caller must audit
    independent provenance of each new oracle response separately.
    """
    planned = plan_distinct_cycle_queries(transitions, feedback)
    try:
        parser, cost = distinct_verified_discover(
            transitions, feedback, extra_answers)
    except CyclePlanError as exc:
        if str(exc) != 'CONTRADICTORY_OR_UNIDENTIFIABLE_EVIDENCE':
            raise
        if fallback_replies is None:
            raise FallbackRequired(
                'TWO_NEW_PAID_RESPONSES_REQUIRED_PER_ORIGINAL_CLAIM') from exc
    else:
        if fallback_replies is not None:
            raise FallbackRefused('UNREQUESTED_FALLBACK_RESPONSES')
        return parser, {
            'mode': 'fast',
            'original_verifier_bits': len(feedback),
            'distinct_challenge_bits': len(planned.queries),
            'fallback_bits': 0,
            'total_paid_bits': len(feedback)+len(planned.queries),
            'repaired_original_indices': (),
            'error_model': 'one corrupted bit maximum across fast-path evidence'}
    corrected, changed = repair_original(feedback, fallback_replies)
    from .discovered_binding_v51 import discover, UnsupportedGrammar
    from .verifier_graph_v47 import ContradictoryFeedback
    try:
        parser = discover(transitions, corrected, require_full_budget=False)
    except (UnsupportedGrammar, ContradictoryFeedback) as exc:
        raise FallbackRefused('REPAIRED_EVIDENCE_UNIDENTIFIABLE') from exc
    return parser, {
        'mode': 'fallback',
        'original_verifier_bits': len(feedback),
        'distinct_challenge_bits': len(planned.queries),
        'fallback_bits': 2*len(feedback),
        'total_paid_bits': 3*len(feedback)+len(planned.queries),
        'repaired_original_indices': changed,
        'error_model':
            'one corrupted fast-path bit and correct independent fallback replies'}
