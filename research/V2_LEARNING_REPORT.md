# V2 consolidated learning report — accepted student (2026-11-23)

> **Correction 2026-11-25:** this report is a historical snapshot. The authoritative accepted
> student is `V2/comprehension/three-hop-integration`, weights `c91a3c2d…b990`, file SHA
> `9595fb7f…558c` — **always read `output/academy/ledger/accepted.json` and verify SHA before use**.
> The table below (`5921b1b0…`) records the earlier two-hop acceptance and is preserved as history.
> Current active/closed lines are indexed in `research/V2_RESEARCH_STATUS.md` (2026-11-25 update).

This is the contract-mandated consolidated record for the currently accepted V2 student. It
gathers checkpoint digests, data provenance, new-skill performance, prior-skill retention, and
honest cost/limit notation in one artifact. Source of truth for acceptance is
`output/academy/ledger`; this report cites it and does not replace it.

## Student identity (verified from ledger, 2026-11-24)
| Field | Value |
|---|---|
| Lesson ID | `V2/comprehension/two-hop-chaining` |
| Neural weights SHA-256 | `5921b1b0b679187481183acbb159e4f8747179ef4513baf435cd2c3153318f1b` |
| Checkpoint file | `output/two-hop-v1/seed-43219/step-00002800.pt` |
| Checkpoint file SHA-256 | `2284a6a14b4545e27c78668dbd82827c79fae047f803d5f1fdbfed04179f2850` (verified match) |
| Parent checkpoint SHA-256 | `6777c94f3dd503f26a0368b432a857c9179385bd79bc6075b5bb7a6133567d82` (the `5093732c…` category-relation lesson) |

**Note (2026-11-24):** the lineage now runs `98cec6c3…` (uncertainty repair) → `5093732c…`
(category relations, 3/3 seeds) → `5921b1b0…` (two-hop chaining, 3/3 seeds). Earlier failed
attempts (`256c1a51…` premature promotion, v1/v2 category) are preserved as research in
`CATEGORY_SEED_CONFIRMATION_RESULT.md` and `CATEGORY_V2_RESULT.md`.
| Status / scope | `accepted_development`; development continuation only — not V1/F2/K0 or sentence mastery |
| Review caliber | owner-authorized self-review, **not** independent confirmation |
| Acceptance policy | max loss increase 0.4; min new improvement 0.0 |

## Lineage (one continuing student, immutable hashes)
1. Two-fact verification (`c9d34705…`) — 95% exam / 97.5% fresh seed.
2. Familiar-word abstention (`508a4420…`) — 99.2% / 97.5%; the originally failing input abstains.
3. Retention repair / uncertainty-guided selection (`98cec6c3…`) — patient 0→100%, two-fact 76→100%, retention −0.049. Lesson content chosen by the student's own errors (`UNCERTAINTY_LOOP_EVIDENCE.md`).
4. Category relations & relational reasoning (`5093732c…`, PROMOTED 2026-11-24) — sealed nonce 99.58% with per-class recall ≥0.983; held-out template 94.4–96.3%; abstention 0.975–1.000; all prior skills 1.000; letter delta +0.186. Passed 3/3 seeds. See `CATEGORY_V3_RESULT.md`.
5. Two-hop relational chaining (`5921b1b0…`, PROMOTED 2026-11-24) — genuine transitive inference on unseen nonce entities: sealed 0.996–1.0 with yes/no recall ≥0.99, broken-chain 0.975–1.0 (real chain tracking), held-template 0.944–0.994, full retention. Passed 3/3 seeds. See `TWO_HOP_V1_RESULT.md`.

## New-skill performance — sealed unseen exams (from ledger)
Most exam families scored **1.000** with termination **1.000**: G1 sentence, G2 paragraph,
G3 composition, G4 SMS, construction, facts, paragraph, passages, roles, transformations,
verify, word_classes. Exceptions: abstain 0.975, cue_free 0.9962, greetings 0.950.

## Prior-skill retention (before → after, from ledger)
- Letters: loss 4.6868 → 4.6377; perplexity 108.51 → 103.30 (improved; within the +0.40 limit).
- Source SHA-256 `f40fb9d7…`, 4,680 tokens.
- Scope note recorded by the ledger: "public development, not sealed qualification; bounded deterministic row sample." Do not present this as a sealed qualification result.

## Data provenance and separation
- Frozen tokenizer: `runs/fresh-academy-v2/tokenizer.json` (4,096-token BPE). Architecture and
  weights are the accepted V2 Transformer; no scaling, image pathway or reserved modules.
- Lesson datasets are owner-authorized deterministic exercises (`negative_facts.py`,
  `context_facts`, `greetings_lesson`, `semantic_roles`, etc.). Train / diagnostic / validation /
  sealed-exam separation is maintained by the lesson scripts; generator seeds and full answer
  strings are withheld from training.
- Sealed independent confirmation exams are not used for lesson selection.

## Costs — honest notation
- Accepted checkpoint is at optimizer step **3,500** (`step-00003500.pt`). Per-lesson wall-clock
  time and full token/example totals are **not uniformly recorded in the ledger**; where the
  ledger lacks a figure this report leaves it unstated rather than inventing one. The scratch
  scaling probes (separate, not this lineage) ran 1,500/3,000/5,000 steps on CPU; their wall
  times are in `LOOKAHEAD_FOLLOWUP_PLAN.md`. Hosted CI credits are exhausted — all verification
  is local; no hosted CI pass is claimed.

## Failures and bounded decisions (preserved, not erased)
- Novelty generalization: 14 avenues rejected; see `FINAL_SYNTHESIS.md`. The student is
  output-vocabulary-bound: it reasons about unseen words on closed-set skills but cannot emit
  an unseen multi-token answer under tied-head argmax.
- Lookahead auxiliary objective: robust per-seed directional benefit, but never cleared the
  pre-registered 0.85 bar across seeds/budgets; line closed, no in-lineage run.
- Owner decision 2026-11-23: **Option A (scope refinement)** adopted. Closed-set generalization
  is the project's demonstrated reusable-representation result; novel-token emission is a
  measured architectural boundary, not a near-term gate. No gate widened, no new lineage.

## What this report does NOT claim
- No novel-token emission capability, no new lineage, no architecture change.
- No "understanding" inferred from training loss or memorized examples.
- No independent-confirmation caliber for the acceptance review (it is owner-authorized self-review).

## Next bounded work
Pre-registered, not yet run: `MULTIFACT_VERIFICATION_PLAN.md` (extend the working two-fact
verification to three-fact relational chaining within closed-set output vocabulary). Requires a
notification before the expensive CPU run and fixed pre-registered gates.
