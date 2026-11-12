# Frozen protocol ROUTING4 - gate-aligned selection and early stop

Written before any ROUTING4 training. Predecessors: [`ROUTING.md`](ROUTING.md),
[`ROUTING2.md`](ROUTING2.md), [`ROUTING3.md`](ROUTING3.md). Same parent, same
lesson, same replay quota, same gate, same seeds.

## Measured evidence from ROUTING3 (10 runs)

- Public gate pass rate 4 of 10 (seeds 80, 81, 84, 87). ROUTING2 was 2 of 10
  and ROUTING1 was 0 of 4, so the denser protection and the finer checkpoint
  search both helped.
- Every failure was still one or two examples on 16-row position contexts or
  on the `same` 3:last cohort.

## One methodological change, and one parameter change

1. **The routing lesson is now treated as a binary skill by the evaluator**
   (`routing` joins `BINARY_SKILLS`). Rationale: the checkpoint selector and
   the early-stop rule must rank checkpoints on the SAME metrics the gate
   checks. Before this change the selector saw only the routing lesson's
   overall accuracy, while the gate also requires the two answer classes to
   be at 0.95 or better; the early stop could also not fire while the
   position skills were unqualified. With the change, the selector's weakest
   metric now includes the routing classes, and the early stop fires exactly
   when every skill qualifies - which is the protocol's stated rule.
2. **Check interval 10 -> 5 steps.** 200 checkpoints per run instead of 100.
   Rationale: the passing state occupies a narrow region of weight space and
   the failures are single examples, so the search over checkpoints is the
   lever that has actually moved the pass rate (0/4 -> 2/10 -> 4/10).

Nothing else changes: same parent (`7cebe66f...`, weights `16df3549...`),
same routing lesson built from the committed public splits, same replay quota
(engine 1, copy_symbol 1, copy_sequence 2, symbol 2, same 4, position1 4,
position2 4, position3 4, combine 2 = 24 slots; 8 new rows = 4 routing
groups), AdamW 0.001, batch 32, max 1,000 steps, seed 20261112 primary and
seeds 80-88 for the arms and characterization, all reported whatever they
are.

## Disclosure required with the result (unchanged)

The checkpoint is selected on public validation and the gate is measured on
public validation, so the public pass rate is an optimistic DEVELOPMENT
measure, not a promotion result. The reserved confirmation examination stays
unopened and is the only unbiased test.

## Pre-registered falsification

If ROUTING4 does not beat ROUTING3's 4 of 10, the conclusion is that the
public gate at 118,528 parameters is dominated by single-example noise over
~50 metrics, and the next step is Option D of the design review (ADR for
explicit operation-code conditioning or a larger student, with a clean
baseline) together with a documented statistical review of the gate's
denominators. No further parameter tuning of this same lesson is allowed
after that.

## Hard boundaries (unchanged)

Reserved confirmation never opened. No promotion, no acceptance, no Academy
claim. Candidates preserved outside Git under `output/comparison-routing/v4/`.
CPU only, no network, no credentials.

**Execution record (ROUTING4):** 10 runs (primary 20261112, seeds 80-88).
**THE COMBINED GATE PASSED IN 4 OF 10 RUNS** (seeds 80, 81, 84, 87) - the same
count as ROUTING3, so the pre-registered falsification fires: no further
parameter tuning of this lesson is allowed. All four passing seeds were
re-verified read-only from the preserved weights with the weight fingerprints
and the parent hash re-checked (research/comparison-routing/verification/).
The remaining failures were single examples in 16-row position categories.
No promotion, no acceptance. Evidence:
research/comparison-routing/summary.json.
