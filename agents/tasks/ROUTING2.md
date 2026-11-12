# Frozen protocol ROUTING2 - operation routing with denser protection and finer checkpoint search

Written before any ROUTING2 training. Predecessor protocol:
[`agents/tasks/ROUTING.md`](ROUTING.md). Design basis:
[`research/comparison-design-review/DESIGN_REVIEW_2.md`](../../research/comparison-design-review/DESIGN_REVIEW_2.md)
(Option A, first execution).

Same parent, same lesson, same gate, same seeds. Only three parameters change,
and each change answers a measured failure of ROUTING1.

## Measured evidence from ROUTING1 (4 runs, 44 checkpoints)

- The routing skill is LEARNED: held-out conflict-group accuracy 0.9375 / 0.9792
  / 1.0 / 1.0 (threshold 0.95); routing accuracy >= 0.95 at 7-10 of the 11
  checkpoints of each run; the parent's routing accuracy was 0.6506.
- The whole-string comparison SURVIVED: `same` accuracy 0.9922 at the selected
  checkpoint (parent boundary 0.9922); the copying skills held
  (engine/copy_symbol/combine 1.0, copy_sequence 0.9922, symbol 0.9961).
- What still fails is the position lessons' own context metrics. Over the 44
  checkpoints the failing metrics were: position1 context 44, position2
  context 42, position3 context 38, position class metrics 43, same cohorts 29,
  copying classes 10. The position lessons had received only 2 of 32 batch
  slots (6.25%) while half of every batch was routing rows drawn from the same
  comparison structures, so their non-conflict contexts were diluted.
- The closest checkpoint missed by ONE example on ONE metric (seed 82, step
  1000: position1 `target_only_negative` 15/16 against a 0.95 floor).

## Changes (nothing else)

1. **Replay slots 16 -> 24.** The new portion becomes 8 rows = 4 complete
   routing groups. Quota (sums to 24, every prior lesson named, binary quotas
   even): engine 1, copy_symbol 1, copy_sequence 2, symbol 2, same 4,
   position1 4, position2 4, position3 4, combine 2.
   Rationale: the position lessons' context metrics are the measured failure;
   their share of the batch doubles from 6.25% to 12.5%, and the routing rows
   halve, which the ROUTING1 evidence shows is affordable because the routing
   skill was already at 0.95 by step 100-200.
2. **Check interval 100 -> 25 steps.** 20 checkpoints per run instead of 11.
   Rationale: the gate compares about fifty metrics at once, several of them
   over 16-row contexts where one example is 6.25%; a finer search over
   checkpoints is the cheapest way to find a state that satisfies all of them.
3. **Max steps 1000 -> 500.** Rationale: the routing skill is learned early,
   and a shorter budget halves the accumulated drift in the protected skills.

Everything else is identical to ROUTING1: parent (`7cebe66f...`, weights
`16df3549...`), the routing lesson built from the committed public splits, the
boundary rule (every required metric within 0.05 of its parent value; engine
and copy_symbol must stay 1.0), the new-skill gate (held-out group accuracy
>= 0.95, routing accuracy >= 0.95, per-class accuracy >= 0.95), the position
qualification gate, AdamW 0.001, batch 32, optimizer reset at the boundary,
seed 20261112 for the primary run and seeds 80, 81, 82 for the arms, all
reported whatever they are.

## Pre-registered falsification

If ROUTING2 produces 0 passing runs across the primary run and the three seed
arms, the conclusion is that the student cannot hold the nine skills' metrics
simultaneously at 118,528 parameters, and the next step is Option D of the
design review (an ADR for explicit operation-code conditioning or a larger
student, with a clean baseline). No further parameter tuning of this same
lesson is allowed after that.

Hard boundaries (unchanged)

The reserved confirmation set is never opened. No promotion, no acceptance, no
Academy claim. Candidates preserved outside Git under
`output/comparison-routing/v2/`. CPU only, no network, no credentials.

**Execution record (ROUTING2):** 10 runs (primary 20261112, seeds 80-88). The
routing skill held out of sample in 10 of 10 runs (held-out conflict-pair
accuracy 0.9375-1.0) and the whole-string comparison and copying skills were
retained. **THE COMBINED GATE PASSED IN 2 OF 10 RUNS** (seeds 80 and 84); every
failure was one or two examples in a 16-row position category or the
first-position cohort of the identical-string question. The passing seeds were
re-verified read-only from the preserved weights with the hashes re-verified.
Evidence: research/comparison-routing/summary.json. No promotion, no
acceptance.
