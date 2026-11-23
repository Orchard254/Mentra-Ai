# Pre-registered next lesson — three-fact verification + two-hop chaining (2026-11-23)

Status: **pre-registered, NOT RUN. AMENDED after review 2026-11-23.** This is the bounded
next lesson under Option A (scope refinement). It extends the working closed-set two-fact
verification (`c9d34705…`, inherited by the accepted student).

## Review corrections applied (2026-11-23)
The first draft was "lookup with distractors," not chaining, and used one seed with same-generator
held-out items. The following were AMENDED before any run:
1. Added a genuine **two-hop chaining exam** with nonce words, scored separately.
2. Sealed exam is **balanced 50/50 yes/no**; report accuracy **and yes-recall and no-recall**.
3. **Held-out forms and purposes** (≥2 each) excluded from training; that score reported beside the main one.
4. **Three training seeds** from the parent; gate must pass on **≥2 of 3** seeds.
5. Report **K0–K2 and G1–G4** accuracy on **each child checkpoint**.

## Hypothesis
The two-fact skill reflects a reusable "check the claim against the passage" operation. Test two
things separately: (a) does it **scale to more evidence** (3 facts, any position), and (b) does the
student **chain two facts** (A is a young B; B is a C ⟹ A is a C) on nonce words? Both stay in
closed-set output vocabulary (`yes`/`no`), which the student can emit — no novel-emission work.

## Exam design (four separate scores per seed)
- **3-fact lookup (main):** passage with 3 distinct subject/purpose facts in random order;
  question about one subject and a purpose. Answer `yes` if that subject has that purpose in the
  passage, else `no`. Balanced 50/50. Uses `context_facts.FORMS`/`PURPOSES` and
  `negative_facts.MIRROR_QUESTIONS`.
- **3-fact held-out-form/purpose:** same, but built ONLY from ≥2 forms and ≥2 purposes excluded
  entirely from training. Reported beside the main score.
- **Two-hop chaining (separate exam):** nonce-word relational chains. Templates such as
  "A is a young B. B is a C. Is A a C?" (yes) and a swapped non-sequitur (no). Answer `yes`/`no`
  only. nonce entities are held out by seed; relation vocabulary is closed-set. Balanced 50/50.
  This requires combining two facts, not scanning one.
- **Per-class recall:** for every exam above report `exact_accuracy`, `yes_recall`, `no_recall`
  (a constant-`yes` predictor must fail via `no_recall ≈ 0`, not just via aggregate balance).

## Data separation
- Train / diagnostic / validation / sealed exam with distinct fixed seeds; disjoint subject and
  nonce pools. Record split fingerprints (SHA-256) and generator seeds. No full example, question,
  or answer string reused across splits. Verify exact-text overlap = 0 before scoring.
- Held-out forms/purposes never appear in any training row (verify by scan before training).

## FIXED gates (set before the run; no widening after results)
| Gate | Threshold |
|---|---|
| 3-fact lookup, sealed exam, per seed | exact accuracy ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95 |
| 3-fact held-out-form/purpose exam, per seed | exact accuracy ≥ 0.95 |
| Two-hop chaining exam, per seed | exact accuracy ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95 |
| Two-fact verification retention | ≥ 0.95 |
| Abstention retention | ≥ 0.95 |
| Termination rate | 1.00 |
| Loss regression on retention probes | ≤ +0.40 |
| Lineage integrity | parent weights SHA-256 == `98cec6c31fe8…`; data fingerprints recorded |
| **Seed robustness** | **gate must pass on ≥2 of 3 seeds (report all three)** |

## Controls (must fail, or the result is void)
- Constant-`yes` and constant-`no` predictors: each must fail via the opposing class recall ≈ 0.
- Shuffled-passage control: rotate the facts so the claim no longer follows; passage-blind
  predictors must collapse.
- Held-out-form/purpose score reported beside main; a large gap indicates template memorization.

## Per-checkpoint reporting (requirement #5)
For **each** of the 3 child checkpoints, report:
- 3-fact lookup, held-out-form/purpose, two-hop chaining (accuracy + yes/no recall),
- **K0 / K1 / K2** accuracy (existing KICD development exams, `output/kicd-lineage/data/k*_development.jsonl`),
- **G1 sentence / G2 paragraph / G3 composition / G4 SMS** (existing `PRIOR_EXAMS` in `scripts/surface_form.py`),
- two-fact verification and abstention retention, termination, retention delta, real CPU cost.

## Decision rule
- **Gates pass on ≥2 of 3 seeds + controls fail correctly:** promote the best passing child
  through the ledger with immutable parent/child hashes; record costs; re-verify all prior skills.
- **Otherwise:** keep `98cec6c3…` untouched, record the negative in `research/`, do not promote
  or widen any gate. Seed spread is recorded even on failure.

## Notification requirement
Owner requires notification before any expensive in-lineage CPU run. This lesson is NOT started
until that notification is given and acknowledged. Sequence: (1) cheap data/control smoke test —
**the first smoke test used the old lookup-only design and is superseded by this amendment**; a
revised smoke test must cover the two-hop exam and per-class recall — (2) notification, (3) full run.

## Open gap from review (recorded, not silently closed)
No prior avenue was a **pure random-token copy curriculum** where the answer string is copied
verbatim from the prompt using held-out tokens (the classic way small Transformers learn a copy
head). The pointer decode was 0/120 (inference-time), and byte drills trained emission, not
prompt-copy. This remains untested and is NOT part of this lesson; it would need separate
pre-registration and, if it changed checkpoint shape, explicit owner direction.
