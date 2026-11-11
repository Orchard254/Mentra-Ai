"""No-Torch V54 topology properties; no protected data or answer-informed queries."""
import random
import unittest
from collections import defaultdict
from mentra.distinct_cycle_v54 import plan_distinct_cycle_queries
from mentra.active_cycle_v53 import plan_cycle_queries


def row(i):
    values = list(range(12))
    random.Random('V54-row-' + str(i)).shuffle(values)
    return tuple(values)


def sample(edges):
    lookup = {n: row(n) for edge in edges for n in edge}
    before = row(991)
    after = list(before)
    after[0], after[1] = after[1], after[0]
    actions = ((before, tuple(after), before, 0),)
    feedback = tuple((lookup[a], lookup[b], 0, int(a % 2 == b % 2))
                     for a, b in edges)
    return actions, feedback, lookup


def graph_consistent(actions, feedback):
    adjacency = defaultdict(list)
    for a, b, c, j in actions:
        for ch in range(4):
            parity = int(ch == j)
            adjacency[ch, a].append((b, parity))
            adjacency[ch, b].append((a, parity))
    for a, b, j, same in feedback:
        adjacency[j, a].append((b, 1-same))
        adjacency[j, b].append((a, 1-same))
    seen = {}
    for start in list(adjacency):
        if start in seen:
            continue
        seen[start] = 0
        stack = [start]
        while stack:
            vertex = stack.pop()
            for other, parity in adjacency[vertex]:
                target = (vertex[0], other)
                sign = seen[vertex] ^ parity
                if target in seen and seen[target] != sign:
                    return False
                if target not in seen:
                    seen[target] = sign
                    stack.append(target)
    return True


class V54StandaloneTopologyTests(unittest.TestCase):
    def check_case(self, edges):
        actions, feedback, lookup = sample(edges)
        old = plan_cycle_queries(actions, feedback)
        plan = plan_distinct_cycle_queries(actions, feedback)
        self.assertEqual(len(plan.queries), len(old.queries))
        self.assertLessEqual(plan.original_claim_repeats, old.original_claim_repeats)
        reverse = {value: index for index, value in lookup.items()}
        extra = tuple((a, b, j, int(reverse[a] % 2 == reverse[b] % 2))
                      for a, b, j in plan.queries)
        self.assertTrue(graph_consistent(actions, feedback + extra))
        for i, (a, b, j, bit) in enumerate(feedback):
            flipped = list(feedback)
            flipped[i] = (a, b, j, 1-bit)
            self.assertFalse(graph_consistent(actions, tuple(flipped) + extra))
        for i, (a, b, j, bit) in enumerate(extra):
            flipped = list(extra)
            flipped[i] = (a, b, j, 1-bit)
            self.assertFalse(graph_consistent(actions, feedback + tuple(flipped)))
        return plan

    def test_four_disconnected_edges_have_zero_repeats(self):
        plan = self.check_case([(0, 1), (2, 3), (4, 5), (6, 7)])
        self.assertEqual(plan.original_claim_repeats, 0)
        self.assertEqual(plan.extra_verifier_bits_required, 4)

    def test_one_isolated_edge_requires_repeat_at_fixed_cost(self):
        plan = self.check_case([(0, 1)])
        self.assertEqual(plan.original_claim_repeats, 1)

    def test_100_random_disconnected_forests(self):
        for seed in range(100):
            rng = random.Random('V54-FOREST-' + str(seed))
            edges = []
            offset = 0
            for count in (rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)):
                edges.extend((offset + i, offset + rng.randrange(i))
                             for i in range(1, count))
                offset += count
            rng.shuffle(edges)
            with self.subTest(seed=seed):
                plan = self.check_case(edges)
                self.assertEqual(plan.original_claim_repeats, 0)

    def test_60_random_multigraphs(self):
        for seed in range(60):
            rng = random.Random('V54-MULTI-' + str(seed))
            edges = []
            offset = 0
            for count in (rng.randint(2, 8), rng.randint(2, 8)):
                es = [(offset + i, offset + rng.randrange(i))
                      for i in range(1, count)]
                for _ in range(rng.randint(0, 5)):
                    a, b = rng.sample(range(offset, offset+count), 2)
                    es.append((a, b))
                edges.extend(es)
                offset += count
            with self.subTest(seed=seed):
                # Fully cyclic components may have no challenge edge to swap;
                # universal zero-repeat is NOT promised.
                self.check_case(edges)

    def test_original_answer_bit_is_not_consulted_by_planner(self):
        actions, feedback, _ = sample([(0, 1), (2, 3), (4, 5)])
        modified = [(a, b, j, 1-bit) for a, b, j, bit in feedback]
        self.assertEqual(plan_distinct_cycle_queries(actions, feedback),
                         plan_distinct_cycle_queries(actions, modified))


if __name__ == '__main__':
    unittest.main()
