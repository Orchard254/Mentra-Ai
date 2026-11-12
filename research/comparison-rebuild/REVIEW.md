# Comparison rebuild — learning report (stage 1 pass; stage 2 never certified)

Date: 2026-11-12. Base: `main` @ `1c139f8`. Branch `research/comparison-rebuild`.
Protocol: [`agents/tasks/REBUILD.md`](../../agents/tasks/REBUILD.md)
(Option A: rollback to the verified preserved parent; protective replay over
**all** trained lessons; boundary per metric, not as one scalar).

## Verification

- Parent `output/imported/same-candidate.pt`: file SHA256 `7cebe66f…`, weights
  fingerprint `16df3549…` (unchanged all run); strict load; 118,528 params.
- Public data only: the reserved confirmation set is **not present** in this
  working copy, and the runner fails closed on any filename containing
  "confirmation". No promotion, no acceptance, no Academy claim from this run.
- Recovery note: the training stages completed and saved their candidates; only
  the aggregation JSON crashed (Path serialization). `recover.py` re-derived the
  verdicts from the preserved weights WITHOUT re-training (no optimizer
  constructed; fingerprints re-verified: both `weight_fingerprint_match` true).
  A prior run-aborted protocol (`position1-protocol.aborted.json`) is preserved
  for provenance of the pre-training quota-balance fix.

## Lineage-authenticity guarantee

Rollback from the damaged head (post PR #69) to the verified original preserved
checkpoint restores the best comparison lineage state before any new lesson.
Determinism re-confirmed: this run's baseline reproduces the earlier recorded
scores exactly (engine/copy_symbol/copy_sequence/symbol = 1.0; position1
0.8125; position2 0.9219; position3 0.8125; combine 1.0; same 0.9922).

## Stage results (rebuild)

| Stage | New skill at selection | Combined gate | Detail |
|---|---|---|---|
| engine → copy_sequence | 1.0 | n/a | never retrained, unchanged |
| symbol | 1.0 | n/a | unchanged |
| **position1** | **1.0 (64/64)** | **PASS** (step 500) | all four POS1 contexts 16/16 |
| position2 | 1.0 (64/64) | **FAIL** (0 of 11 checkpoints passed) | new skill fine; prior skills broken |
| position3 | — | not reached | |
| combine | — | not reached | |
| same | — | not reached | |
| legacy-SAME (reference only) | 0.9844 | — | |

## The decisive measurement: per-checkpoint gate table

[`gate_table.py`](gate_table.py) applies the frozen combined gate to **every**
evaluation point in the progress history (not just the selected candidate),
using the same boundary progression as `run.py`. Result:
[`gate-table.json`](gate-table.json).

| Stage | Evaluation points | Points passing the combined gate | New skill ≥0.95 |
|---|---|---|---|
| position1 | 11 | **1** (step 500) | 9 / 11 |
| position2 | 11 | **0** | 11 / 11 |

This changes the earlier reading of the position2 failure. It is **not** "one
example short at selection": **no checkpoint produced by the position2 lesson
in 1,000 steps satisfied the retention boundary.** Every position2 failure was
on a *previously trained* skill, never on the new skill — the new skill itself
was at 1.0 at six of the eleven points (≥0.95 at all eleven).

Which prior skills broke, and when (position2 stage):

| Checkpoint | New skill | Prior skills that failed the boundary |
|---|---|---|
| step 1 | 1.0 | position3 |
| step 100 | 0.9688 | position2 (new skill), position3, same |
| step 200 | 1.0 | copy_sequence, position3, same |
| step 300 | 0.9844 | position2 (new skill), position1, same |
| step 400 | 0.9844 | position2, copy_sequence, position1, position3, same |
| step 500 | 0.9844 | position2, symbol, position1, position3, same |
| step 600 | 1.0 | copy_sequence, position3, same |
| step 700 | 1.0 | copy_symbol, copy_sequence, symbol, position1, same |
| step 800 | 1.0 | copy_sequence, symbol, position3, same |
| step 900 | 1.0 | copy_sequence, position1, same |
| step 1000 | 0.9844 | position2, copy_sequence, same |

`same` broke at 10 of 11 points, `position3` at 6, `copy_sequence` at 6.

## Which checkpoint was selected, and why

The selection rule (pre-existing, unchanged) ranks by the **weakest required
metric** across the new skill and all retained skills, then by the lowest
public validation loss.

- position1 → **step 500**: weakest metric 0.9375 (position3
  `off_target_positive` 15/16, within its boundary) and the best public loss
  among the tying points. New skill 1.0; SAME cohorts all 16/16.
- position2 → **step 1**: step 1 and step 1000 tied on the weakest metric
  (0.9375), and step 1 had the lower public validation loss, so the earliest
  checkpoint was selected. The saved position2 candidate is therefore the
  parent plus **one** optimizer step. It is preserved as UNACCEPTED evidence,
  not as a deliverable student. (Every later state failed on `same`, e.g.
  step 1000 broke SAME `3:last` at 15/16; no later checkpoint was better on
  the combined gate either — the table above proves it.)

## Why the position2 gate failed (exact metric)

Boundary for the position2 stage = the position1-pass state, in which position3
was at 0.9844 with `target_only_negative` **16/16** and `off_target_positive`
15/16, and SAME's four cohorts were all 16/16. At the selected position2
candidate, `position3.target_only_negative` fell to **15/16 (0.9375 < 0.95)**
and SAME's cohorts stayed 16/16. Under the frozen rule that a metric mastered
at a 1.0 boundary must stay ≥0.95, that single example fails the gate.
Engine/copy_symbol (=1.0 route) and position1's 1.0 were retained perfectly.

## Multi-seed arms (POS1 comparison; authorization: POS1 passed in rebuild)

Six matched runs from the identical verified parent, seeds {80, 81, 82}:
uniform16 replay (control) vs the declared POS1 rebuild quota (treatment).

| Arm · seed | combined gate | new skill | failed boundary skills at selection |
|---|---|---|---|
| uniform16 · 80 | FAIL | 1.0 | copy_sequence, same |
| uniform16 · 81 | FAIL | 1.0 | position2, position3, same |
| uniform16 · 82 | FAIL | 0.9844 | copy_sequence, position3 |
| targeted16 · 80 | FAIL | 1.0 | copy_sequence, position2, position3, same |
| targeted16 · 81 | FAIL | 0.9844 | position3, same |
| targeted16 · 82 | FAIL | 0.9844 | position2, position3, same |

**6/6 fail.** Counting this rebuild, the protocol reached new-skill ≥0.95 in 6
of 7 attempts but the full combined gate passed in **1 of 7** (the rebuild
seed), and within the rebuild stage itself only **1 of 11** checkpoints passed.
The unbroken hard wall is not acquiring a new position skill — it is keeping
the still-unmastered comparison skills (`same`, `position3`) from slipping
under strict per-metric boundaries.

Costs: 6,000 optimizer steps and 192,000 presentations across the six arms
(each arm ran the full 1,000 steps because the gate never passed, so there was
no early stop; the best candidate was selected per arm), ≈3 min CPU total.
Per-metric attribution computed read-only from each preserved candidate by
[`arm_summary.py`](arm_summary.py) (no re-training, no weights written); the
compact result is [`arms-summary.json`](arms-summary.json) and the full
per-step arm reports stay outside Git under `output/comparison-rebuild/arm-*/`.

## Costs

- position1: 1000 steps, 16,000 new + 16,000 replay presentations, answer-token
  total unavailable (not flushed before the aggregation crash; NOT estimated),
  fit-loop ≈25 s.
- position2: 1000 steps, 16,000 new + 16,000 replay presentations, token total
  unavailable (same reason), ≈28 s (timestamp deltas).
- Baseline, per-step gate table, arm attribution and recovery: minutes of CPU,
  no training.
- Arms: 6,000 steps, 192,000 presentations, ≈3 min CPU.
- No monetary cost, no network, no credentials, no GPU.

## Status vs goal

- **Achieved and verified:** the student can learn a *corrected* position
  comparison on unfamiliar examples (position1: 64/64 public validation, all
  four contrast contexts 16/16) from the verified preserved parent, under the
  strongest protection this project has applied, with the whole-string SAME
  check fully retained (its four cohorts 16/16 at the selected checkpoint).
- **Not achieved:** position2 gate certification, position3 discipline, and
  combined SAME certification. The per-checkpoint table shows the position2
  lesson produced no certifiable checkpoint at all — teaching it kept
  overwriting `same`, `position3` and the copying skills.
- **Robustness:** POS1's pass is real but seed-fragile (1 of 7 attempts, 1 of
  11 checkpoints). It must not be described as a stable capability.
- Two failed ENFORCED approaches in a row (#70; rebuild stage 2) mean the next
  attempt MUST be a recorded design review plus a new pre-registered protocol —
  not another blind retry.

## Rollback / preservation

All candidates (including the failed position2 `eca4e01b…` and the passing
position1 `6cd99c8f…`) and parents are preserved outside Git under
`output/comparison-rebuild/`; hashes are recorded in `rebuild-report.json` and
`arms-summary.json`. Rollback point = the imported verified original parent;
intermediary checkpoints can be discarded on demand.
