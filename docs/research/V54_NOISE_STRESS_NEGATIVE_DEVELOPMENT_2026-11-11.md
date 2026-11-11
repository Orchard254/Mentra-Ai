# V54 noisy-oracle negative control — reconstructed development (2026-11-11)

**VERDICT: V54 remains DRAFT and NOT production-safe.** This report does not supersede the historical V52 results. These are **offline graph-level and reconstructed V51 parser** analyses, NOT native-repository CI, not a 6-skill native run, not real human-verifier reliability, and not independently fresh seeds. GitHub Actions remains unavailable due to exhausted account credit. Protected seeds \`64801–64805\` never used.

## Deterministic 2-bit falsifier

V54's new cross-tree queries remove exact question repeats (132 -> 0 in this historical cohort) but still leave graph cuts of size 2. For each channel, contract action-connected observations, find vertices with exactly two incident verifier edges, and flip **both** of those edges' parity bits. This is equivalent to toggling the unobserved component sign, so parity constraints remain consistent even though both verifier claims are wrong.

On the existing three historical development seeds, codebook A:
- Seed 64701: **81** degree-two cut candidates; **57** produced graph-consistent evidence accepted by a locally reconstructed V51 symbolic parser.
- Seed 64702: **88** candidates; **68** accepted by reconstructed parser.
- Seed 64703: **92** candidates; **77** accepted by reconstructed parser.

This is **202 accepted corrupted-evidence examples out of 261 candidate cuts**, not a 202/261 estimate of real error likelihood. No changed heldout parser outputs were observed in these accepted cases, so do **not** label them 202 wrong final predictions. However a consistency-only integrity gate cannot certify the truth of these claims.

## Independent-bit-noise sensitivity (exploratory, seeded simulation)

Use original development seeds \`64701–64703\`, codebook A only (B is a recoding), **250 simulated attempts per seed per error rate and method** = **750 attempts per displayed rate/method**. Each verifier bit is independently flipped with probability p. V52 is *modeled* from its documented bridge-confirmation/refusal algorithm; V54 uses the locally reconstructed V51/V54 graph. A clean result means the final graph is consistent and its retained bits match oracle truth. A silent-wrong-evidence result means graph consistency passed but at least one retained verifier answer is wrong, **not necessarily wrong task predictions**.

| Bit-flip probability | V52 clean / refused / silent wrong evidence | V54 clean / refused / silent wrong evidence |
|---:|---|---|
| 0% | 750 / 0 / 0 | 750 / 0 / 0 |
| 0.1% | 662 / 88 / 0 | 658 / 92 / 0 |
| 0.5% | 406 / 342 / 2 | 442 / 305 / 3 |
| 1% | 202 / 548 / 0 | **276 / 467 / 7** |
| 2% | 61 / 685 / 4 | **80 / 662 / 8** |

This is **stochastic development simulation**, not causal evidence of deployed reliability. Results vary with deterministic seed, run count, and simplified graph-only evaluation. It is enough to reject the assertion that V54 is multi-error-safe. Neither V52 nor V54 shows a robust low-refusal verifier under these noise assumptions.

V54's clean-case paid verifier cost remains **626** across six calibrations vs V52 **1,128**, but retry costs and corrupted-evidence acceptance erode that advantage. Total source/skill training cost and native pretrained-transfer benefit are **not** measured.

## Recommended next decision

1. Do **not** replace V52 by V54 as the safety default. Keep V54 optional and experimental.
2. Investigate a fail-closed adaptive fallback: V54 cheap fast-path, then obtain additional *fresh paid confirmations* only after an inconsistency, repair original bits if independent repeat answers agree. This handles a narrower **one fast-path corrupted bit + clean fallback oracle** assumption, not arbitrary multi-error/correlated faults.
3. Measure all-in labels, CPU, memory, retries and accepted wrong evidence. Run authentic repo tests in the local environment rather than requiring GitHub Actions.
4. Stop expanding verifier heuristics indefinitely. Resume the central unsolved V46/V47 task: prove transferable representations and reduced total marginal acquisition cost against strong scratch controls, under actual shared-weight retention.

**No merge, no protected-seed unlock, and no breakthrough claim.**
