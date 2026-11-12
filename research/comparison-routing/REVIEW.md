# Operation routing - learning report

Date: 2026-11-12. Base: `main` @ `45a9731`. Branch `research/comparison-routing`.
Protocols: [`agents/tasks/ROUTING.md`](../../agents/tasks/ROUTING.md),
[`ROUTING2.md`](../../agents/tasks/ROUTING2.md),
[`ROUTING3.md`](../../agents/tasks/ROUTING3.md),
[`ROUTING4.md`](../../agents/tasks/ROUTING4.md).
Design basis:
[`research/comparison-design-review/DESIGN_REVIEW_2.md`](../comparison-design-review/DESIGN_REVIEW_2.md).

## The problem, in plain terms

The student could answer "are these two strings identical?" but it could not
answer "do position 1 (or 2, or 3) of these two strings match?" for the SAME
two strings without giving up the first answer. Every attempt to teach the
second question had damaged the first.

## The cause (measured, not guessed)

For one pair of strings, the two questions can have opposite answers: the
strings differ in position 2, so "identical?" is NO while "does position 1
match?" is YES. The student's public test set contains exactly those pairs in
the hard category of every position question, and the parent student failed
there and nowhere else:

| question | hard category | parent | other categories |
|---|---|---|---|
| position 1 | 5 / 16 | | 15-16 / 16 |
| position 2 | 11 / 16 | | 16 / 16 |
| position 3 | 4 / 16 | | 16 / 16 |
| identical? | first-position cohort 15 / 16 | | other cohorts 16 / 16 |

So the student was learning "which answer fits these letters" instead of
"which question am I being asked". Teaching it the harder question moved the
boundary and broke the easier one.

## The fix

One new lesson, called **routing**: for each of those conflicting pairs, the
lesson contains BOTH questions about the same pair, and the batch always
carries both members of a pair together. The student can no longer satisfy
one answer by remembering the letters, because the other answer for the same
letters is right there in the same batch. It has to read which question it
was asked.

The lesson is built from the committed public data only (96 teaching pairs,
48 held-out pairs), and every previously taught skill is replayed in the same
batch so nothing is forgotten while it learns.

## Results

| Protocol | runs | cleared the whole gate | routing skill >= 0.95 | held-out pairs >= 0.95 |
|---|---|---|---|---|
| routing1 (16 replay slots, 1000 steps) | 4 | **0** | 4 / 4 | 3 / 4 |
| routing2 (24 replay slots, 500 steps, check every 25) | 10 | **2** | 10 / 10 | 8 / 10 |
| routing3 (same, check every 10, 1000 steps) | 10 | **4** | 10 / 10 | 9 / 10 |
| routing4 (gate-aligned selection, check every 5) | 10 | **4** | 10 / 10 | 9 / 10 |

For comparison, the previous protocol (the rebuild in PR #72) cleared the
whole gate in **0 of 7** attempts, and its new skill was never certified on
held-out examples.

What the passing runs look like (ROUTING3/4, seeds 80, 81, 84, 87):
held-out conflicting pairs 48 / 48, routing accuracy 1.0, all three position
questions qualified (every category 16 / 16), the identical-string question
kept its boundary, engine / copy-symbol / combine at 1.0, copy-sequence
0.9922, symbol 0.9961. The passing seed was re-checked from the saved
weights with the hashes re-verified (`verification.json`).

What still fails, in the other runs: usually ONE or TWO examples, always in a
16-row category of a position question (15 / 16) or in the first-position
cohort of the identical-string question. The project standard treats 15 / 16
as not mastered, so the bar was not lowered to let these through.

## Honest limits

- The pass rate is **10 of the 34 runs** across the four protocols (four
  distinct seeds passed: 80, 81, 84, 87). The method works and the student
  learns the new skill, but the certificate is not reliable yet. It is not
  described as a capability.
- The checkpoint is chosen on the public test data and the gate is also
  measured on the public test data, so the pass rate above is an optimistic
  development number, not a promotion result. The reserved confirmation
  examination was never opened and remains the only unbiased test.
- Nothing is promoted or accepted. The parent checkpoint is still recorded as
  `officially_accepted: false`.
- The per-checkpoint evidence showed no single checkpoint that passed
  everything before routing3/routing4; the improvement came from searching
  more checkpoints, which is also why the number is optimistic.

## Costs

- 34 runs, 24,155 optimizer steps, 1,639,959 answer tokens, about 26 minutes
  of CPU in total, no GPU, no network, no monetary cost.
- One training run is 30-90 seconds on 2 CPU threads.
- All candidates are preserved outside Git under `output/comparison-routing/`;
  no weights are in Git.

## What happens next (decided by the pre-registered falsification rule)

ROUTING4 did not beat ROUTING3, so the pre-registered rule in
[`ROUTING4.md`](../../agents/tasks/ROUTING4.md) fires: **no further parameter
tuning of this lesson**. The next candidate steps, in order of cost:

1. **More training data for the weak categories** (data change, no new
   architecture). The position questions' teaching sets contain only 32
   distinct pairs per category, while the test categories use different
   pairs; a larger public teaching pool with the test pools untouched would
   attack the generalisation gap directly.
2. **A documented statistical review of the gate's denominators.** The gate
   compares about fifty metrics at once, several over 16-row categories where
   one example is 6.25%; a review of whether that is the right instrument
   must be recorded, not quietly relaxed.
3. **Option D of the design review**: an ADR for explicit operation-code
   conditioning or a larger student, with a clean scratch baseline. This
   costs a full re-run of the ladder and needs the owner's acknowledgement
   because it changes the student itself.

## Preserved and reproducible

- `run.py` - the runner (baseline / run / arms / verify modes).
- `gate_table.py` - the per-checkpoint gate table.
- `summarize.py` + `summary.json` - the compact evidence table for all runs.
- `baseline.json` - the parent's scores, the boundary for every metric.
- `interference_audit.py` / `conflict_analysis.py` (in
  `research/comparison-design-review/`) - the cause analysis.
