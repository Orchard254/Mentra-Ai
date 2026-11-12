# Frozen protocol ROUTING3 - same routing lesson, finer checkpoint search, more settling time

Written before any ROUTING3 training. Predecessors: [`ROUTING.md`](ROUTING.md),
[`ROUTING2.md`](ROUTING2.md). Same parent, same lesson, same gate, same seeds.
Only two parameters change, each answering a measured failure of ROUTING2.

## Measured evidence from ROUTING2 (10 runs)

- The new routing skill is LEARNED and held out of sample: held-out conflict
  group accuracy 0.9375-1.0 in 8 of 10 runs, routing accuracy 0.9518-1.0,
  against a parent routing accuracy of 0.6506.
- The whole-string comparison and the copying skills are retained.
- **Public gate pass rate: 2 of 10** (seeds 80 and 84 passed every gate
  component; seeds 20261112, 81, 82, 83, 85, 86, 87, 88 failed).
- Every failure was a small number of single examples on 16-row position
  contexts, e.g. `position2.context:target_with_other_negative` 15/16 and
  `position3.context:target_only_negative` 15/16 against a 0.95 floor. The
  project standard treats 15/16 as not mastered, so the floor is not lowered.
- With the routing lesson at 4 groups per batch and the doubled replay share,
  the student needs more steps before the protected skills settle, and the
  passing state occupies a narrow region of weight space.

## Changes (nothing else)

1. **Check interval 25 -> 10 steps, max steps 500 -> 1000.** 100 checkpoints
   per run instead of 20. Rationale: the failing metrics are single examples
   inside 16-row contexts, so a state that satisfies every metric at once is
   rare but reachable; searching 100 checkpoints instead of 20 multiplies the
   chance of finding one. The longer budget also lets the protected skills
   settle under the doubled replay share.
2. Nothing else changes: same parent, same routing lesson, same replay quota
   (engine 1, copy_symbol 1, copy_sequence 2, symbol 2, same 4, position1 4,
   position2 4, position3 4, combine 2 = 24 slots, 8 new rows = 4 routing
   groups), same AdamW 0.001, same batch 32, same gate, same seeds
   (20261112 primary, 80/81/82 arms, 83-88 characterization), all reported
   whatever they are.

## Disclosure required with the result

The checkpoint is selected on public validation and the gate is also measured
on public validation, so the public pass rate is an optimistic DEVELOPMENT
measure, not a promotion result. The reserved confirmation examination stays
unopened and is the only unbiased test; it is not used for selection here.
Any statement of capability must carry this caveat.

## Pre-registered falsification

If ROUTING3 produces 0 passing runs across the primary run and the seed arms,
the conclusion is the same as ROUTING2's: the student cannot hold the nine
skills' metrics simultaneously at 118,528 parameters, and the next step is
Option D of the design review (ADR for explicit operation-code conditioning or
a larger student, with a clean baseline). No further parameter tuning of this
same lesson is allowed after that.

## Hard boundaries (unchanged)

Reserved confirmation never opened. No promotion, no acceptance, no Academy
claim. Candidates preserved outside Git under `output/comparison-routing/v3/`.
CPU only, no network, no credentials.

**Execution record (ROUTING3):** 10 runs (primary 20261112, seeds 80-88).
**THE COMBINED GATE PASSED IN 4 OF 10 RUNS** (seeds 80, 81, 84, 87). The
routing skill held in 10 of 10 runs and the held-out conflict pairs reached
the 0.95 floor in 9 of 10. The remaining failures were single examples in
16-row position categories. No promotion, no acceptance. Evidence:
research/comparison-routing/summary.json.
