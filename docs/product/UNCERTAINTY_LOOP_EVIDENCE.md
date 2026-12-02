# Uncertainty-guided learning — accepted evidence (2026-11-21)

## Claim

A self-selecting, uncertainty-guided learning loop **has accepted evidence** in
V2: `V2/comprehension/uncertainty-repair` (`98cec6c3…`, ledger
`accepted_development` **at time 2026-11-21**). Training content was chosen by the student's own
measured errors, then verified on unseen exams and gated by the ledger.
**Not current accepted identity:** current accepted on `main` is `output/character-cvc-assembly-v1/seed-42/step-00000720.pt` `cd29634…`, verified `accepted.json` + `accepted()`; historical accepted evidence is not rewritten; see [`docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`](../operations/CURRENT_ACCEPTED_CHECKPOINT.md).

## What was done (verifiable artifacts)

1. **Probe (read-only):** the accepted parent was tested on two skill pools with
   teacher labels. The student's own wrong answers were the selection signal:
   - 300 patient-question false abstentions (`I do not know.` when the answer was
     present in the passage) — a *miscalibrated uncertainty signal*;
   - 108 two-fact verification errors.
2. **Selection:** only those error cases (plus full rehearsal/contrast) became the
   lesson's TRAIN rows. `output/uncertainty-guided/plan.json` records
   `selection.mechanism = "parent's own wrong answers"` with counts 300/108.
3. **Gates fixed before training:** patient ≥95%, two-fact ≥95%, every other
   accepted skill ≥95%, termination 1.0, retention inside +0.40, exact parent.
4. **Result:** `output/uncertainty-guided/result.json` — `passed: true`,
   `ledger: accepted_development`. Ledger record status `accepted_development`,
   `academy_qualification.passed: true`. Patient 0%→99%, two-fact 76–79%→100%,
   all guards ≥95%, retention −0.049.
5. **First run rejected** (error-selected rows alone, verify 83.3%) — preserved
   as a `rejected` ledger record. The accepted child added full contrast
   rehearsal. Both records remain in the ledger.

## Why this satisfies "use evidence and uncertainty to guide further learning"

- The **evidence** is the student's measured errors on a held-out diagnostic pool;
  no teacher model or hardcode selects the lesson.
- The **uncertainty signal** is explicit: false abstention is the student
  expressing "I do not know" on an answerable question — a direct
  self-reported-uncertainty failure. It was the primary selection criterion.
- The **loop** is probe → select → train → verify → ledger decision, with the
  accepted student protected and the negative run preserved.

## Honest scope

- This is a single, bounded loop on the accepted lineage, not an autonomous
  always-on curriculum agent. It demonstrates the mechanism, not unlimited
  self-direction.
- The `rehearsal_selector.py` and format-matched transfer work are additional
  instruments; they are NOT required for the evidence claim above, which already
  passed the project's gates.
- Positive transfer remains unmeasured (the fresh-scratch test was negative as
  designed; the matched-control design was invalidated before running). That is
  a separate capability from uncertainty-guided selection.

## Conclusion

The objective's "evidence/uncertainty-guided learning has no accepted evidence"
was true when written but is now resolved by `V2/comprehension/uncertainty-repair`.
No further loop needs to be accepted to satisfy that sub-goal; the remaining open
capability is generalization to unfamiliar words (unseen-noun role ceiling ~88%).
