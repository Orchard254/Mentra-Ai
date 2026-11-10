# Mentra — bounded transition-family discovery (local CPU development)

**Status: engineering milestone and negative active-query result; NOT a Foundation V1 success.**

## Question

Can the learner distinguish finite cycles, directed paths, and branching structures without assuming in advance that the answer is a cycle? Can uncertainty-driven teacher queries reduce cost compared with querying states in a fixed order?

## Assumptions (explicit priors)

- All state IDs are known and the number of states is fixed, here **5**.
- The true system belongs to one of three **hand-specified** families: a single directed cycle visiting all states; a single directed Hamiltonian path; or a connected tree oriented away from one root with at least one branching vertex. Other graph types are outside the hypothesis space.
- A teacher query for one state reveals its **complete outgoing-neighbor set**. This is stronger than observing one transition or a next-state sample.
- The candidate library enumerates 649 labeled models: **24 cycles, 120 paths, 505 branching trees**. A minimax candidate-elimination rule with a uniform prior on surviving models selects the next query state; the fixed control selects the lowest unqueried state.
- The inference algorithm is symbolic and built with an explicit hypothesis library. It is **not a learned neural reasoning procedure**.

## Method and outcomes

The implementation checks all observations for valid state IDs and contradictory answers; it maintains only the models consistent with evidence. It reports a rule family **only** when all surviving models belong to the same family, and reconstructs a complete mapping **only** when exactly one model survives. Missing or inconsistent evidence is not silently filled in.

An exhaustive local evaluation tested all 649 five-state models, with two goal modes (**family classification** vs **exact graph reconstruction**) and two query policies (**fixed** vs **uncertainty-based**). All 2,596 runs reached their requested goal within five queries, and every returned answer matched the generating model.

| Family | Models | Mean queries: family | Mean queries: exact |
| --- | ---: | ---: | ---: |
| Cycle | 24 | 5.00000 | 5.00000 |
| Path | 120 | 4.20000 | 4.20000 |
| Branching rooted tree | 505 | 2.32277 | 3.80594 |

**Positive result:** if only the *family* is required, the learner can stop after identification. In branching trees this saves 1.48317 full-neighborhood queries on average, or **39.0%** relative to exact reconstruction. The average across all 649 models is 2.76888 vs 3.92296 teacher queries, but this population is dominated by branching trees; the family-balanced means are 3.84092 vs 4.33531.

**Negative result:** the minimax uncertainty selector chose the exact same query sequences as the fixed-order strategy for all 649 models. It obtained **no query reduction**. In one local run, it took 0.58076 seconds versus 0.23760 seconds for fixed order, because candidate scoring introduces overhead. Single-run CPU timings are descriptive, not stable speed benchmarks. The tie result also recurred in exhaustive 3-state (11 models) and 4-state (70 models) development checks.

A one-step branching observation may establish the family without the exact graph; insufficient observations remain explicitly ambiguous. Deliberately conflicting repeated teacher answers, self-loops, and graphs outside the three families are rejected as out of scope.

## Verification and reproducibility

- The previous integrated local snapshot passed 151 tests; 20 new transition-family tests bring the locally integrated suite to **171/171 passing**. This is not full GitHub PR CI.
- To run focused tests: python -m unittest discover -s tests -p 'test_transition_family_discovery.py' -v.
- To regenerate exhaustive results: python scripts/benchmark_transition_discovery.py transition_discovery_dev_results.json.
- Full raw 649-model records and a test log are retained in the local evidence archive. The PR commits the executable benchmark and this compact result summary rather than large generated data.
- No saved neural weights or protected V46 fresh seeds were used or changed in this transition-family diagnostic.

## Research verdict

This is a **correctness and early-stopping improvement for a bounded, supplied hypothesis class**, not evidence that Mentra autonomously learns graph algebra or that AGENT pretraining reduces costs across skill families. Information-rich full-neighborhood queries and an exchangeable hypothesis space make the proposed uncertainty selector redundant.

Next research gate: devise an observation protocol where graph family and state coverage are uncertain (e.g., partial/noisy next-state observations), predeclare its data and cost policy, then compare active query selection to fixed and random controls. Continue to count teacher queries, CPU overhead, old-skill retention, and foundation-teaching costs. Keep protected V46 seeds untouched and the PR in draft.
