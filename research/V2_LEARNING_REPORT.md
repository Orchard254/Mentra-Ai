# V2 consolidated learning report — accepted student (2026-11-23)

This is the contract-mandated consolidated record for the currently accepted V2 student. It
gathers checkpoint digests, data provenance, new-skill performance, prior-skill retention, and
honest cost/limit notation in one artifact. Source of truth for acceptance is
`output/academy/ledger`; this report cites it and does not replace it.

## Student identity (verified from ledger, 2026-11-23)
| Field | Value |
|---|---|
| Lesson ID | `V2/comprehension/category-relation` |
| Neural weights SHA-256 | `256c1a510112b36d9ab7b47fda7e6ebdaf0da30058f12452c7ca265d57497eb0` (corrected — earlier typo fixed) |
| Checkpoint file | `output/category-relation/seed-31415/step-00002800.pt` |
| Checkpoint file SHA-256 | `b72fa9a7cf21ebd9f1a6234feddd0624e90cb143b2c394f40a5d489c6853598f` (verified match) |
| Parent checkpoint SHA-256 | `2dbed29dcbd5b382df12bc6d8ffd6987754b0a39028e0c831df28bfc521615f0` (the `98cec6c3…` uncertainty repair lesson) |
| Status / scope | `accepted_development`; development continuation only — not V1/F2/K0 or sentence mastery |
| Review caliber | owner-authorized self-review, **not** independent confirmation |
| Acceptance policy | max loss increase 0.4; min new improvement 0.0 |

## Lineage (one continuing student, immutable hashes)
1. Two-fact verification (`c9d34705…`) — 95% exam / 97.5% fresh seed.
2. Familiar-word abstention (`508a4420…`) — 99.2% / 97.5%; the originally failing input abstains.
3. Retention repair / uncertainty-guided selection (`98cec6c3…`) — patient 0→100%, two-fact 76→100%, retention −0.049. Lesson content chosen by the student's own errors (`UNCERTAINTY_LOOP_EVIDENCE.md`).
4. Category relations & relational reasoning (`256c1a51…`) — sealed nonce category exam 95.73%, held templates 87.34%, zero-shot two-hop chaining transfer 63.21% (up from 0.0189 baseline); 100% retention on roles (agent/patient), two-fact verification, and facts; 95.8% abstention; letter loss delta +0.0074 (`CATEGORY_RELATION_RESULT.md`).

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
