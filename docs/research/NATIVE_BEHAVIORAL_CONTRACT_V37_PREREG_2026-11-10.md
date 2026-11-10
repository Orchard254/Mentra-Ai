# Mentra V37 — finite behavioral reuse contracts (preregistered offline audit)

**Date:** 2026-11-10. **Branch:** `research/concept-formation-v1-2026-11-09`. **PR #26 remains draft/unmerged.** No changes to Foundation threshold files.

## Question and epistemic split

V36 met its known-pool 96% quality criterion but falsely reused 1/5 rare noun exceptions, proving that approximate quality is not exact behavioral equivalence. V37 introduces two explicitly different policy claims:

- `exact`: an old route is certified equivalent **only over the complete, static 256-train plus 96-validation known input pools**, with all 352 truth labels checked and zero mismatches. This is not an unseen-world guarantee.
- `quality96`: independently randomized finite-population zero-error verification with probability at most 0.025 per split (Bonferroni 0.05) of accepting a *fixed* candidate below 96% true known-pool accuracy, conditional on zero observed errors in 24+8 prechosen form witnesses. This makes **no exact-equivalence claim**, even if 352-label `full96` accepts.
- Schema contract: if inputs contain a never trained noun/voice/verb/tense/polarity/question token, refuse reuse **before asking labels**, route to `EXPAND_REPRESENTATION`. At inference, an unknown token must cause abstention. This is a provided schema, not learned semantics.

## Locked experiment design

Development seeds `57001–57003`; fresh reserved seeds `57101–57105`; no overlapping seed. Three arms: `quality96`, `exact`, `full96`. Six teacher-only cases: `REPEAT`, `FORM_EXCEPTION`, `NOUN_EXCEPTION`, `UNSEEN_NOUN`, `UNSEEN_VOICE`, `FUTURE_TRUTH_SHIFT`. Fixed 8-noun, 4-verb grammar, per-seed 256/96/128 train/validation/test examples with **disjoint ordered-noun pairs**, no prior-task labels replayed. Frozen *perfect AGENT pointer proxy* outputs are supplied as predictions. This is **NOT a new native `MentraLM` training experiment**, not proof of neural transfer or retention; optimizer steps=0. Case name must not enter independent sample seed; preplanned first 32 labels cover all (voice,verb,polarity,tense) forms without seeing target labels.

For the `quality96` arm, selecting 24/8 probes and sampling another 65/53 *independently without replacement* yields 150 labels for a matching route. In strict `exact`, zero mismatches over the whole known pool is necessary. `full96` checks all 352 labels and accepts splitwise rates >=.96. On contradiction, decisions must be `LEARN_NEW` (the training/annotation cost of an actually added neural route is **not** measured here); unknown tokens must instead require representation expansion. Explicitly report queried labels, projected 352-label fallback cost, truth mismatches evaluated after routing, and wrong held-out answers *if* an invalid reuse were taken.

## Prospective adjudication gates

1. Integrity: GitHub source, tests, preregistration and development summary committed and fetched back **before** any fresh-seed scoring; source hashes recorded; targeted tests 16/16.
2. Exact same-pool guarantee: zero `exact` reuse on either exception case (FORM/NOUN) across five fresh seeds, full reuse of the original REPEAT over known 352-label pools. No acceptance before full truth when no mismatch.
3. Correct probability-accounting: accepted quality matches should request exactly 150 labels and carry explicit finite 0.05 upper bound on below-96% acceptance conditional on stated assumptions; no exact equivalence wording. Record all quality false exact matches rather than calling them failures of 96% contract.
4. OOD: all three arms refuse unseen noun and unseen voice in every seed without querying labels, label support must be enforced at inference. **No claim that the student understands or learns unknown tokens.**
5. Future drift: `FUTURE_TRUTH_SHIFT` should demonstrate impossibility: present train/validation identical to REPEAT, future truth changes invisibly. Even exhaustive current labels should still accept; record future errors as an *unsolved problem*, not as a pass of generalized semantic safety.
6. Cost: report full main annotation request totals, projected label cost when new route is needed, and distinguish them from zero optimizer steps in this proxy experiment. Relative gains, if any, are annotation queries on known repeated tasks, not faster genuine skill learning. Do not claim strict exact reuse with fewer than all 352 labels.

If any gate or hash check fails, stop fresh trials and record deviation; do not tune methods on fresh seeds. `V36` and earlier science verdicts remain unchanged. Full original-repository CI is not implied by isolated tests.
