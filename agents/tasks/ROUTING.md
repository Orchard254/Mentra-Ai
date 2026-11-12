# Frozen protocol - operation routing on conflicting comparison pairs

Written before any training for this protocol. Design basis:
[`research/comparison-design-review/DESIGN_REVIEW_2.md`](../../research/comparison-design-review/DESIGN_REVIEW_2.md)
(Option A). Owner delegated the path choice ("I only need is results").

Base: `main` @ `45a9731` (PR #72 merged). Parent: the verified preserved
checkpoint `output/imported/same-candidate.pt`, file SHA256
`7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6`, weights
fingerprint `16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae`.
Must be re-verified before every load; no other parent is allowed.

## Hypothesis

The student cannot answer "are these two strings identical?" and "does
position k match?" differently for the same operand pair. Teaching it that
discrimination explicitly, with both labels for one pair present in the same
batch, lets it learn the position comparison WITHOUT breaking the whole-string
comparison or the copying skills.

## The lesson (one bounded lesson)

Lesson name `routing`, built by `mentra.data.foundations.routing_rows` from
the committed public splits:

- Training groups: the conflicting operand pairs of the TRAINING pools
  (32 per position lesson, 96 groups). Both members of a group are in the
  training data.
- Held-out groups: the conflicting operand pairs of the VALIDATION pools
  (16 per position lesson, 48 groups). Both members come from validation
  pools, so the whole group is unseen during training.
- Every group holds exactly one '0' row and one '1' row.
- No new data file is generated: the routing lesson is derived from the
  committed public data, so the manifest hashes stay authoritative.

Batch: 32 examples. 16 are drawn as 8 complete routing groups (the sampler
never splits a group). 16 are replay drawn from the nine previously trained
lessons. Class balance: the 8 groups supply 8 '0' and 8 '1'.

## Replay quota (sums to 16; every prior lesson named; binary quotas even)

engine 1, copy_symbol 1, copy_sequence 2, symbol 2, same 2, position1 2,
position2 2, position3 2, combine 2.

## Training

AdamW 0.001, batch 32 (16 routing rows + 16 replay rows), CPU 2 threads,
optimizer reset at the lesson boundary (declared), seed 20261112, max 1,000
steps, public check every 100 steps, weakest-group selection with public
answer-loss tie-break, early stop at the first fully passing check.

## The gate (all must hold at the selected checkpoint)

1. **New skill** - routing: held-out group accuracy >= 0.95 (both members of a
   group must be right) AND overall routing validation accuracy >= 0.95 AND
   per-class ('0' and '1') accuracy >= 0.95.
2. **Position skills** - `qualifies('position1'|'position2'|'position3')`: every
   required metric >= 0.95, i.e. both answer classes and ALL FOUR contexts at
   16/16 (15/16 = 0.9375 does NOT pass).
3. **Retention** - every previously trained skill keeps each required metric
   within 0.05 of its boundary value measured on the parent before this
   lesson. Boundaries: engine/copy_symbol 1.0 (must stay 1.0); copy_sequence
   1.0; symbol 1.0; combine 1.0; same 0.9922 with cohorts 3:first 15/16,
   3:middle 16/16, 3:last 16/16, 3:all 16/16; position1/2/3 at their parent
   values (accuracy 0.8125 / 0.9219 / 0.8125 and their four contexts).
   A metric whose parent value was 1.0 must stay >= 0.95; a metric whose
   parent value was below 1.0 may fall to (parent value - 0.05).
4. No metric may be missing: missing required coverage scores zero.

## Multi-seed rule (pre-registered)

After the primary run, the SAME protocol is run unchanged with seeds 80, 81
and 82 from the same parent, and all three results are reported whatever they
are. A single passing seed is reported as fragile, never as a capability.

## Stop rules

- If the gate fails, the candidate is saved as UNACCEPTED, the parent is kept,
  and the failure is reported with the exact failing metrics.
- If the primary run passes but a seed arm fails, that is reported as a
  partial result; nothing is promoted.

## Costs reported per run

optimizer steps, routing/replay presentations, answer tokens trained, wall
time, parent and candidate SHA-256, and the exact failing metrics if any.

## Hard boundaries

- The reserved confirmation set is never opened; the runner fails closed on
  any path containing "confirmation".
- No promotion, no acceptance, no Academy claim, from this protocol.
- All candidates preserved outside Git under `output/comparison-routing/`.
- No paid resources, no network, no credentials, CPU only.

**Execution record (ROUTING1):** the routing lesson is LEARNED - held-out
conflict-pair accuracy 0.9375 / 0.9792 / 1.0 / 1.0 against a parent routing
accuracy of 0.6506, and the whole-string comparison plus the copying skills
were retained (same 0.9922, copy_sequence 0.9922, symbol 0.9961,
engine/copy_symbol/combine 1.0). The COMBINED GATE PASSED IN 0 OF 4 RUNS: the
position lessons' own 16-row categories still fell to 15/16 (a category with
a 1.0 boundary has a 0.95 floor and 15/16 = 0.9375), and no checkpoint of any
run satisfied every metric at once. Evidence:
research/comparison-routing/summary.json and the per-checkpoint table
research/comparison-routing/gate-table.json. The candidates are preserved
outside Git under output/comparison-routing/. No promotion, no acceptance.
