"""V54 exploratory post-planner: replace duplicate verifier repeats with cross-tree links.

All planning uses unlabeled graph topology. Two within-component challenge
edges can be exchanged for two cross-component edges without changing query
count or losing cycle coverage. This does NOT resist arbitrary correlated
errors, and remains a fixed-grammar detection/refusal experiment.
"""
from __future__ import annotations
from dataclasses import dataclass
from .active_cycle_v53 import plan_cycle_queries, CyclePlanError


class _UF:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def signature(q):
    a, b, channel = q
    return min(a, b), max(a, b), channel


@dataclass(frozen=True)
class DistinctCyclePlan:
    queries: tuple
    initial_verifier_bits: int
    bridge_indices: tuple
    cycle_indices: tuple
    extra_verifier_bits_required: int
    original_claim_repeats: int
    repeated_extra_query_signatures: int
    base_original_claim_repeats: int
    swapped_query_pairs: int
    bridges_by_channel: tuple


def plan_distinct_cycle_queries(transitions, feedback):
    base = plan_cycle_queries(transitions, feedback)
    uf = [_UF() for _ in range(4)]
    for b, a, c, j in transitions:
        for graph in uf:
            graph.union(tuple(b), tuple(a))
    for a, b, j, e in feedback:
        uf[j].union(tuple(a), tuple(b))

    queries = list(base.queries)
    original = {signature((a, b, j)) for a, b, j, _ in feedback}
    comp = [uf[j].find(a) for a, b, j in queries]
    if any(uf[j].find(a) != uf[j].find(b) for a, b, j in queries):
        raise CyclePlanError('BASE_QUERY_ENDPOINTS_CROSS_COMPONENT')

    # Only swap previously unmodified queries, keeping the two-path proof
    # valid. Prefer pairing two duplicates, from distinct original components,
    # but permit pairing a duplicate and a nonduplicate if necessary.
    free = set(range(len(queries)))
    swaps = 0
    while True:
        repeated = [i for i in sorted(free)
                    if signature(queries[i]) in original]
        if not repeated:
            break
        chosen = None
        sigs = {signature(q) for q in queries}
        for i in repeated:
            a, b, j = queries[i]
            partners = sorted((k for k in free if k != i
                               and queries[k][2] == j and comp[k] != comp[i]),
                              key=lambda k: (signature(queries[k]) not in original, k))
            for k in partners:
                c, d, _ = queries[k]
                for first, second in (((a, c, j), (b, d, j)),
                                      ((a, d, j), (b, c, j))):
                    s1, s2 = signature(first), signature(second)
                    if s1 == s2 or s1 in original or s2 in original:
                        continue
                    if s1 in sigs or s2 in sigs:
                        continue
                    chosen = (i, k, first, second)
                    break
                if chosen:
                    break
            if chosen:
                break
        if not chosen:
            break
        i, k, first, second = chosen
        queries[i], queries[k] = first, second
        free.remove(i)
        free.remove(k)
        swaps += 1

    final = tuple(queries)
    added_sigs = [signature(q) for q in final]
    return DistinctCyclePlan(
        queries=final, initial_verifier_bits=base.initial_verifier_bits,
        bridge_indices=base.bridge_indices, cycle_indices=base.cycle_indices,
        extra_verifier_bits_required=len(final),
        original_claim_repeats=sum(s in original for s in added_sigs),
        repeated_extra_query_signatures=len(added_sigs) - len(set(added_sigs)),
        base_original_claim_repeats=base.original_claim_repeats,
        swapped_query_pairs=swaps, bridges_by_channel=base.bridges_by_channel)


def distinct_verified_discover(transitions, feedback, additional_feedback):
    """Fail closed without a response to every exact requested challenge.

    The caller, not this learner, obtains and charges the fresh verifier bits.
    Shapes and graph consistency are checked here; provenance must be audited
    separately by the evaluator.
    """
    from .discovered_binding_v51 import discover, UnsupportedGrammar
    from .verifier_graph_v47 import ContradictoryFeedback

    plan = plan_distinct_cycle_queries(transitions, feedback)
    if (not isinstance(additional_feedback, (list, tuple))
            or len(additional_feedback) != len(plan.queries)):
        raise CyclePlanError('MISSING_OR_EXTRA_PAID_QUERIES')
    combined = list(feedback)
    for expected, answer in zip(plan.queries, additional_feedback):
        if not isinstance(answer, (tuple, list)) or len(answer) != 4:
            raise CyclePlanError('BAD_CHALLENGE_RECORD')
        a, b, j, bit = answer
        if type(j) is not int or type(bit) is not int or bit not in (0, 1):
            raise CyclePlanError('INVALID_CHALLENGE_TYPES')
        if (not isinstance(a, (tuple, list))
                or not isinstance(b, (tuple, list))
                or (tuple(a), tuple(b), j) != expected):
            raise CyclePlanError('UNREQUESTED_OR_REORDERED_CHALLENGE')
        combined.append((tuple(a), tuple(b), j, bit))
    try:
        parser = discover(transitions, tuple(combined), require_full_budget=False)
    except (UnsupportedGrammar, ContradictoryFeedback) as exc:
        raise CyclePlanError('CONTRADICTORY_OR_UNIDENTIFIABLE_EVIDENCE') from exc
    return parser, {
        'initial_verifier_bits': len(feedback),
        'additional_paid_verifier_bits': len(plan.queries),
        'total_paid_verifier_bits': len(combined),
        'bridge_count': len(plan.bridge_indices),
        'original_claim_repeats': plan.original_claim_repeats,
        'extra_duplicate_signatures': plan.repeated_extra_query_signatures,
        'swapped_pairs': plan.swapped_query_pairs,
        'error_policy': 'single-error detection/refusal, not correction'}
