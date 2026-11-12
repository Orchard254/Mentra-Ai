# One bounded comparison repair after foundation PR #61

Owner authorized merge and continuation on 2026-11-12. Starting weights are the
last development-passing copy_sequence candidate from the reproduction. This is
an explicit rollback of failed SAME; no student initialization occurs. Parent
hash and matching inherited weight digest required. Optimizer reset declared.

Alternative teaching approach: use three-symbol operands and balance equality
against negatives differing at first, middle, last or all positions. Seed 2917.
Operand pools disjoint across train, validation, exam. No old two-symbol SAME
exam prompt can occur. Train 512, validation 128, exam 256 rows. Independent
confirmation remains pending: generator and evaluator are locally authored.

Freeze before run: existing fit_lesson routine, seed 46, max 1200 steps, lr .001,
batch32, 8 prior-practice replay slots, check validation every100 steps. Select
on public validation and prior validation only. Final exam accessed once after
selection. Stop if either answer class <95%, or any negative-position subgroup
<95%, or earlier skill thresholds fail or copying loses >5 percentage points.
Exposed earlier COPY exams are retention diagnostics, not new confirmation.

No protected-exam-driven retry. A second complete failed teaching approach on
comparison triggers a recorded design review with alternatives. Preserve the
parent and failed candidate. No efficiency claims or official graduation.
