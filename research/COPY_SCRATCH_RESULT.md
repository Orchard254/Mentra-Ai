# Scratch copy-mechanism test — RESULT (2026-11-23)

Pre-registered in `COPY_SCRATCH_PLAN.md`. Fresh scratch `foundation()` models (tied head, frozen
4096 BPE), copy random token strings from prompt to answer. TRAIN pool = ids 101–360; HELD pool =
ids 1000–1259 (never used as training targets). 3 seeds + baseline, 2000 steps, CPU. No repo /
ledger / checkpoint / src changes.

## Harness validation (decisive control)
First run was invalidated for a target-shift bug (`COPY_SCRATCH_HARNESS_NOTE.md`). After the fix,
a diagnostic (`copy_diag.py`) trained ONE seed and tested BOTH pools:
- **SEEN copy learns:** exact 0.000 (step 200) → 0.433 (step 1000) → 0.533 (step 2000); train
  loss 8.34 → 2.56, still descending. Sample: gold `[121,293,124,338,145]` → got
  `[121,293,124,145,338]` (3/5 correct, last two swapped). The copy circuit IS learnable.
- **HELD copy = 0.000 exact, 0.000 teacher-forced.** Sample: gold `[1059,1213,1024,1154,1121]`
  → got `[237,348,257,257]` (training-pool IDs).

So the harness is valid — the copy task works for known tokens — and the held-token failure is
real, not a bug.

## Corrected 3-seed result (copy arm, held-out strings)
| Seed | held exact | held teacher-forced |
|---|---:|---:|
| 4321 | 0.000 | 0.000 |
| 777 | 0.000 | 0.000 |
| 999 | 0.000 | 0.000 |
Baseline control (no copy cue, 1 seed): 0.000. Generations are training-pool IDs (222, 169, 257…).

## Pre-registered bar verdict: FAIL
Bar: held exact ≥ 0.95 on all 3 seeds → B justified; < 0.95 on all 3 → A is the size limit.
All three are 0.000 ⇒ **FAIL**. Per the fixed bar, no new lineage is started and Option B is not
authorized. Accepted student `98cec6c3…` untouched.

## What this actually establishes (honest scope)
This is the cleanest possible isolation of the copy question: no role binding, no competing task,
just copy-from-prompt. Even here, a tied-head student cannot emit token IDs it was never trained
to output — teacher-forced 0.000 shows the output head never assigns held tokens probability, so
they can never win argmax. This STRENGTHENS the Option A boundary: earlier emission failures were
not an artifact of task complexity or interference. The specific mechanism is output-token
addressing in the tied head.

## Honest caveats (do not over-read)
- SEEN copy reached only 0.503 at 2000 steps and was still improving; a longer run would push it
  higher. This does NOT change the held result: held head rows are never valid output targets, so
  more steps will not make held tokens emittable via this tied head.
- This tests a copy TASK on the EXISTING tied-head architecture. It does not implement or refute
  Option B's pointer/addressing readout (which would bypass the tied head). It shows *why* such a
  mechanism would be needed, not that building it is easy or guaranteed. Whether that is worth the
  cost of a new lineage remains an owner decision — not started here.

## Next question
The bar's own wording: at this size/architecture the ceiling is real; the next question is
capacity/different output mechanism, not another copy curriculum. Record this as a genuine
negative. Do not re-run the 14 avenues or tune the closed lookahead line.
