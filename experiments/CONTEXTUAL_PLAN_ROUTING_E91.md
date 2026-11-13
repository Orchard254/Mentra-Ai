# E91 — Learned contextual selection and short composition of immutable operations

**Status:** controlled contextual-routing study; **fails reliability and unsupported-intent gates**. Synthetic supervised task; not official Mentra F1/F2.

## Research question

Can a new neural router learn **when** to use three previously learned frozen capabilities, when to combine two in order, and when to abstain (PENDING)? This follows E90, whose original router handled obvious JOIN/REVERSE cues but often misrouted conflicting instructions.

## Architecture

- Train and freeze ten-symbol foundation (200 optimizer steps).
- Train and freeze three separate two-symbol neural experts (500 steps each): JOIN, REVERSE and SHIFT_FIRST. Check each on 30 wholly withheld input pairs per seed; fingerprint every accepted module.
- Train **new** word embeddings + GRU router to choose one of six action plans: JOIN, REVERSE, SHIFT_FIRST, REVERSE_THEN_SHIFT, SHIFT_THEN_REVERSE, PENDING.
- Execute at most two experts in the order selected, on their **real learned neural outputs**. PENDING executes nothing.
- Train a separate order-insensitive bag-of-words neural router using the same labeled instructions and compare.

Action-plan labels **are supplied during supervised training**. They are not given at inference. This does not show self-discovered intent, independent truth assessment or autonomous neuron creation.

## Bounded protocol

- 80 manually authored **training instruction templates**, each paired with one of 12 non-held-out symbol pairs (80 classifier examples).
- 19 disjoint development templates paired with six other non-heldout pairs; lowest development loss selects checkpoint.
- 24 final test templates, completely absent from training and development, crossed with 30 fully withheld letter pairs: **720 held-out cases per seed**.
- 5 independent seeds 20261113–20261117. At most 160 router epochs. Fixed alphabet `ABCDMNOPRW`.
- Additional held-out probes: conflicting intent, unseen negation, unsupported meaning, irrelevant requests, unsupported chain plans.
- The 720 cases per seed share 24 instructions and 30 pairs; they **are not 720 independent natural-language tasks**.
- No recursive planning, autonomous training triggers, or modification of the frozen experts.

## Local CPU results

| Seed | Sequence-aware neural router | Order-insensitive neural comparator |
| --- | ---: | ---: |
| 20261113 | 91.67% | 83.33% |
| 20261114 | 87.50% | 70.83% |
| 20261115 | 95.83% | 70.83% |
| 20261116 | 91.67% | 70.83% |
| 20261117 | **70.83%** | **79.17%** |
| **Mean** | **87.50%** | **75.00%** |

All frozen experts: 30/30 held-out pairs for each expert and each seed, with unchanged parameter SHA-256 fingerprints throughout router training.

Across 600 test cases per plan: JOIN 480 correct, REVERSE 570, SHIFT_FIRST 570, REVERSE_THEN_SHIFT 570, SHIFT_THEN_REVERSE 450, PENDING 510.

Noncommutative composition check: `REVERSE_THEN_SHIFT(MA) -> BM` versus `SHIFT_THEN_REVERSE(MA) -> AN`.

### Deliberately preserved negative out-of-distribution findings

- Unsupported *meaning* instructions correctly deferred: 18/20.
- Completely unrelated unseen tasks deferred: **8/15**.
- New negated JOIN instructions correctly routed: **1/10**.
- New negated REVERSE instructions correctly routed: **3/10**.
- Unsupported plan requests deferred: **5/15**. Some of those could be meaningful new plans; conservative PENDING is an implementation limitation, not necessarily the correct long-term policy.

**Eight focused local tests passed**. Full private-repository suite and GitHub Actions not independently verified.

## Interpretation

**Limited positive:** A neural router can learn to select several immutable neural capabilities and two short ordered combinations, with aggregate improvement over an order-insensitive neural comparator.

**Scientific gate FAILED:** Not >=95% for every seed; semantic/negation/out-of-domain requests are not reliably understood. One seed falls below the comparator. Explicit PENDING class is not robust uncertainty reasoning.

This experiment is NOT evidence that Mentra can learn anything, truly understands the meaning of MA/AM/MAMA, or has solved forgetting for genuine accepted F1->F2. Preservation is guaranteed by deliberately frozen experts. No official checkpoint, PR #85 or N2.1 protocol may be modified as a consequence.

## Run

```bash
python experiments/contextual_plan_selection_poc.py --seeds 20261113 20261114 20261115 20261116 20261117 --output e91_results.json
python -m pytest tests/experimental/test_contextual_plan_selection_poc.py -q
```

## Next gate

Keep this as a failing regression benchmark. Train and test a stronger intent/abstention mechanism on novel negations, unrelated requests and compositional instructions; pre-register a safety threshold and hold out complete instruction families. Never trigger unbounded automated operation generation or change previously accepted weights.
