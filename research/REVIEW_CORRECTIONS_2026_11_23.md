# Review corrections — 2026-11-23

Independent review of the Option A wrap-up and the drafted next lesson. Corrections applied:

## 1. Persistence overclaim RETRACTED
The "layerwise persistence hypothesis CONFIRMED" reading was over-stated. Corrected in
`LOOKAHEAD_FOLLOWUP_PLAN.md`, `FINAL_SYNTHESIS.md`, `V2_RESEARCH_STATUS.md`:
- The aux0.3 probe's 1.000 is EXPECTED (aux loss trains that readout); it is not independent
  evidence of improved general information survival.
- The only unconfounded result is a modest BASELINE decline (L1 0.256 → final 0.168) on a
  synthetic letter-classification proxy.
- No link to greedy emission. Retained as a bounded observation only, not a mechanism claim.

## 2. Accepted student exam evidence
Ledger shows G1–G4 and other families at 1.000 on sealed exams; retention holds for those. The
report correctly states review caliber is owner-authorized self-review, not independent
confirmation. Note preserved: no multi-seed training check exists for accepted lessons; some
ledger results may not reproduce across training seeds. This motivated requirement #4 below.

## 3. Reviewer question: was there a pure random-token copy curriculum?
**Answer: NO.** We checked the 14 avenues:
- `CAPACITY_TEST_RESULT.md`: byte-emission capacity test trains canonical-prompt → byte-answer
  (or byte→byte) emission of novel strings — the answer is NOT copied from the prompt; it is a
  generative emission target. 30-word regime: train 1.00 / held 0.00; 2000-string regime: held
  plateaus ~0.40–0.48.
- Pointer decode was an INFERENCE-time mechanism (0/120), not a trained copy-head curriculum.
- Byte drills trained emission composition, not verbatim prompt-copy of held-out tokens.
So the classic small-Transformer copy-head curriculum (answer copied verbatim from the prompt
with held-out tokens) is genuinely UNTESTED. This is recorded as an open gap in
`MULTIFACT_VERIFICATION_PLAN.md`, not silently closed. It remains a future direction needing its
own pre-registration and, if checkpoint shape changes, explicit owner direction. Option A was
not reversed by this; the gap is documented honestly.

## 4. Next-lesson plan AMENDED before any run
`MULTIFACT_VERIFICATION_PLAN.md` updated with: two-hop nonce-word chaining exam (separate score,
genuinely requires combining two facts); balanced 50/50 sealed exam with yes/no recall; ≥2 held-out
forms and purposes excluded from training; 3 training seeds with a ≥2-of-3 gate; K0–K2 and G1–G4
accuracy on each child checkpoint. The earlier cheap smoke test used the superseded lookup-only
design; a revised smoke test is required before notification.

## State
Accepted student `98cec6c3…` intact, SHA verified at last check. No gate widened, no new lineage,
no expensive run started. All corrections preserved rather than deleted.
