# Foundation lesson pass bar — owner decision 2026-11-17

**Owner decision:** The pass mark for Foundation-folder lessons is lowered from
the manifest's 95% public bar to **70% exact accuracy** on the unseen exam.

**Owner rationale (verbatim intent):** "we can reduce pass mark to 70 because it
may improve the skill as it is learning the rules of english." The Foundation
lessons are being used to teach Mentra the rules of the curriculum, so the gate
is a progress check, not a final mastery certificate.

**Binding interpretation:**
- A Foundation lesson passes the gate when unseen exact accuracy >= 0.70 and
  termination rate == 1.0, with train/dev operand disjointness and the 15%
  replay/retention check on continuations still enforced.
- The official `mentra v2` ledger still records the decision; the qualification
  record uses the 0.70 threshold and the plan hash of that threshold.
- **Claim boundary:** passing at 70% is NOT 95% mastery and must never be
  reported as such. It means the student reliably learned the operation on
  unseen examples at a foundational level and may continue to the next lesson.
- This decision applies to the Foundation folder lessons only. It does not
  rewrite the manifest's 95% public bar, historical verdicts, or archived
  evidence, and it does not weaken checkpoint/data/retention integrity.
