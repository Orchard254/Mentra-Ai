# Pointer scratch harness note (2026-11-24)

## First run INVALIDATED (harness bug, not a result)
The first execution crashed in `score_baseline` with `AttributeError: 'LanguageModel' object has no
attribute 'base'`: the scorer called `model.base(x)` on a plain `LanguageModel`. Fixed to `model(x)`
and re-ran. No numbers came from the first run; nothing to preserve.

## What the run tests
- Pointer arm: fresh foundation model + bilinear pointer head over source positions 2..7; labels are
  POSITIONS, so held-out token IDs need no trained output row. Copies a length-6 string from prompt.
- Baseline arm: plain tied-head argmax on the same copy task (expected ~0.00).
- Held pool ids 1000..1259 never used in training strings (train pool 101..360).
- Fixed bar from `POINTER_SCRATCH_PLAN.md`: held exact ≥0.95 on all 3 seeds → mechanism works.

## Index verification (done before the run)
Prompt `[BOS, COPY, s0..s5, SEP]`; source positions 2..7 = gold string; training query positions
8..13 predict answer positions 9..14 = gold. Confirmed by print check.

Verdict is read ONLY from the corrected run's `pointer_scratch_out/results.json`.
