# Pre-registered next lesson — three-fact relational verification (2026-11-23)

Status: **pre-registered, NOT RUN.** This is the bounded next lesson under Option A (scope
refinement). It extends the already-working closed-set two-fact verification
(`c9d34705…`, inherited by the accepted student) to three facts whose relation must be
integrated. It stays entirely in closed-set output vocabulary (`yes`/`no`), which the student
can emit — it does not revisit any of the 14 failed novel-emission avenues.

## Hypothesis
The student's two-fact verification generalizes because it learns a reusable "check the claim
against the passage" operation. Increasing to three facts tests whether that operation scales
to integrating more evidence on genuinely new combinations, without any emission change.

## Lesson design
- Build passages with **three** distinct subject/purpose facts using `context_facts.FORMS` /
  `PURPOSES`, following `scripts/negative_facts.py` structure (mirrored questions + minimal-pair
  contrast, `yes` when the queried subject has the queried purpose, `no` when it belongs to a
  different subject). The queried fact may be any of the three positions.
- Use **unseen subject/purpose combinations** (held by disjoint generator seed) in the sealed
  exam; never reuse a training passage, question, or answer string.
- Output is `yes`/`no` only — closed-set. Termination required (`EOS`).
- Split: train / diagnostic / validation / sealed exam with distinct fixed seeds; record data
  fingerprints (SHA-256 of each split) and the generator seed in the result.
- Continue from the accepted weights `98cec6c31fe8…` via the audited new-lesson continuation
  path; declare optimizer handling; keep the 15% previous-lesson rehearsal requirement.

## FIXED gates (set before the run; no widening after results)
| Gate | Threshold |
|---|---|
| New three-fact skill, sealed exam | exact accuracy ≥ 0.95 |
| Two-fact verification retention | ≥ 0.95 |
| Abstention retention | ≥ 0.95 |
| Termination rate | 1.00 |
| Loss regression on retention probes | ≤ +0.40 |
| Lineage integrity | parent weights SHA-256 == `98cec6c31fe8…`; data fingerprints recorded |

## Controls (must fail, or the result is void)
- Constant-answer control (always `yes`) must score near chance, not pass the gate.
- Shuffled-passage control (facts permuted so the claim no longer follows) must fail.
- No sealed exam item may appear in train/diagnostic data (verify by hash before scoring).

## Decision rule
- **All gates pass + controls fail correctly:** promote child checkpoint through the ledger
  with immutable parent/child hashes, record real CPU cost, then re-verify prior skills.
- **Any gate fails:** keep `98cec6c3…` untouched, record the negative in `research/`, diagnose,
  and do not promote or widen any gate.

## Notification requirement
The owner requires notification before any expensive in-lineage CPU run. This lesson is not
started until that notification is given and acknowledged. Route: cheap data/control smoke test
first (small step budget, inspect samples), then the full run only if the smoke test behaves.

## Governance
No new lineage, no architecture change, no emission work, no image pathway. Accepted student
protected throughout. Negatives (including this one, if it fails) preserved. This supersedes no
historical verdict; it is a new bounded lesson under the active V2 track.
