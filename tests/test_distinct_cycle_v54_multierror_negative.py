"""V54 negative control: two corrupt verifier bits can preserve graph consistency.

Runs only historical V46 development seed(s), never protected evaluation data.
This test intentionally proves a LIMIT, not robustness to two wrong answers.
"""
import unittest
from collections import defaultdict
from mentra.discovered_binding_v51 import development_paid_pools, discover
from mentra.native_verifier_feedback_v46 import examples, allowed, state
from mentra.context_binding_v50 import encode_observation
from mentra.distinct_cycle_v54 import plan_distinct_cycle_queries
from mentra.verifier_graph_v47 import ParityUnionFind, ContradictoryFeedback


class _DSU:
    def __init__(self):
        self.parent = {}

    def find(self, v):
        if v not in self.parent:
            self.parent[v] = v
        if self.parent[v] != v:
            self.parent[v] = self.find(self.parent[v])
        return self.parent[v]

    def union(self, x, y):
        x, y = self.find(x), self.find(y)
        if x != y:
            self.parent[y] = x


def graph_consistent(transitions, feedback):
    graphs = [ParityUnionFind() for _ in range(4)]
    try:
        for a, b, c, action in transitions:
            if a != c:
                raise AssertionError('BROKEN_ACTION')
            for channel, graph in enumerate(graphs):
                graph.connect(a, b, int(channel == action))
        for a, b, channel, equal in feedback:
            graphs[channel].connect(a, b, 1-equal)
        return True
    except ContradictoryFeedback:
        return False


def paid_evidence(seed):
    if seed not in (64701, 64702, 64703):
        raise ValueError('DEVELOPMENT_ONLY')
    actions, original, mapping = development_paid_pools(
        seed, action_count=256, verifier_count=64, namespace='A')
    plan = plan_distinct_cycle_queries(actions, original)
    lookup = {}
    for row in examples(seed, 'train'):
        if not allowed(row):
            continue
        observed = tuple(mapping[k] for k in
                         encode_observation(row.tokens(), seed, 'train'))
        truth = state(row)
        if observed in lookup and lookup[observed] != truth:
            raise AssertionError('AMBIGUOUS_SIMULATOR')
        lookup[observed] = truth
    new = tuple((a, b, channel, int(lookup[a][channel] ==
                                    lookup[b][channel]))
                for a, b, channel in plan.queries)
    return actions, tuple(original) + new


def two_edge_cuts(transitions, feedback):
    uf = _DSU()
    for b, a, c, j in transitions:
        uf.union(a, b)
    incidence = defaultdict(list)
    for index, (a, b, channel, answer) in enumerate(feedback):
        x, y = uf.find(a), uf.find(b)
        if x != y:
            incidence[(channel, x)].append(index)
            incidence[(channel, y)].append(index)
    return tuple(tuple(indices) for indices in incidence.values()
                 if len(indices) == 2 and indices[0] != indices[1])


def flip_two(feedback, indices):
    updated = list(feedback)
    for i in indices:
        a, b, j, bit = updated[i]
        updated[i] = (a, b, j, 1-bit)
    return tuple(updated)


class V54MultipleErrorLimit(unittest.TestCase):
    def test_two_bit_graph_cut_is_undetectable_on_each_dev_seed(self):
        for seed in (64701, 64702, 64703):
            with self.subTest(seed=seed):
                transitions, feedback = paid_evidence(seed)
                self.assertTrue(graph_consistent(transitions, feedback))
                cuts = two_edge_cuts(transitions, feedback)
                self.assertTrue(cuts)
                self.assertTrue(any(graph_consistent(
                    transitions, flip_two(feedback, pair)) for pair in cuts),
                    'EXPECTED_TWO_BIT_LIMIT_NOT_FOUND')

    def test_actual_symbolic_parser_can_accept_corrupted_evidence(self):
        transitions, feedback = paid_evidence(64701)
        accepted = False
        for pair in two_edge_cuts(transitions, feedback):
            bad = flip_two(feedback, pair)
            if not graph_consistent(transitions, bad):
                continue
            try:
                discover(transitions, bad, require_full_budget=False)
            except ValueError:
                continue
            accepted = True
            break
        # Accepted evidence is not necessarily wrong final heldout outputs.
        self.assertTrue(accepted, 'NO_TWO_BIT_ACCEPTANCE_FOUND')


if __name__ == '__main__':
    unittest.main()
