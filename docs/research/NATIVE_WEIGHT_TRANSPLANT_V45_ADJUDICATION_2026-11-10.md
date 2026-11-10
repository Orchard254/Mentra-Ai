# Mentra V45 — native group-transplant final adjudication

**2026-11-10. Verdict: SOURCE_QUALIFICATION_PASS; NATIVE_FORWARD_TRANSFER_FAIL; NO_SINGLE_GROUP_CAUSAL_LOCALIZATION; SCRATCH_FULL_CHAIN_1_OF_5; SOURCE_RETENTION_BY_ISOLATION; LEARNING_ECONOMY_NOT_DEMONSTRATED.** Research PR #26 remains **draft/unmerged**. V0.45–V44 evidence and Foundation gates are unchanged.

## Why we ran V45

V43 identified a token-identity sidecar shortcut, and V44 removed it by fitting an actual rank-4 QKV LoRA in native `MentraLM`. The V44 pretrained native model failed while scratch sometimes learned. V45 asked whether the adverse effect of old AGENT pretraining could be localized to embeddings, attention, feed-forward/MLP, or output normalization, without silently replacing old seeds or selecting variants on test outcomes. It compared the full pretrained and scratch bases, four **single-group pretrained-to-scratch** transplants, and four **single-group original-initialization resets in a pretrained network**. All variants use the same corrected involutive intervention setup, `512` action-ID-labelled triples, exact native Transformer, newly trained rank-4 QKV adapter and position-free factor readout, and engineered affine downstream law solver.

## Evidence and preregistration

The experimental source, tests, prospective protocol and three-development-seed summary were **committed and remotely Git-blob checked before running fresh seeds 64601–64605**. All five original pretrained AGENT sources reached source qualification on 96 validation labels; no source was retried or rejected. Five reserved seeds ×10 predeclared arms = **50 complete arm runs**, 6 law tasks per run = **300 stage records**. The local read-only verifier checked all raw files, seed/arm coverage, source qualification logic, frozen-source invariants, exact training budgets, per-task `right <= coverage`, and summary arithmetic. **11/11 focused CPU tests passed both before and after fresh** using Python 3.13.5 and PyTorch 2.10.0+cpu. **Whole-repository CI was not executed.** Individual raw SHA-256 values and Git blob source locks are recorded in `NATIVE_WEIGHT_TRANSPLANT_V45_FRESH_SUMMARY_2026-11-10.json`; the exact source and raw evidence are in the accompanying user evidence archive.

### Fresh results

Each row represents five independent initialization seeds × five *new* skills ×128 heldout items: **3,200 possible new-skill predictions**. A model may abstain if it fails to construct all necessary factor states; **accuracy must not be computed over unattempted test cases**.

| Native base with rank-4 QKV factor LoRA | Full six-skill chains | Right / answered / possible |
|---|---:|---:|
| Fully AGENT-pretrained native | **0/5** | **447 / 512 / 3,200** |
| Entirely untrained native base | **1/5** | **2,308 / 2,432 / 3,200** |
| Scratch with only pretrained embeddings | 0/5 | 956 /1,024 /3,200 |
| Scratch with only pretrained attention | 0/5 | 1,037 /1,152 /3,200 |
| Scratch with only pretrained MLP | 0/5 | 987 /1,152 /3,200 |
| Scratch with only pretrained final normalization | **2/5** | **2,432 /2,432 /3,200** |
| Pretrained resetting embeddings to initial | 0/5 | 635 /768 /3,200 |
| Pretrained resetting attention to initial | 0/5 | 749 /1,024 /3,200 |
| Pretrained resetting MLP to initial | 0/5 | 397 /512 /3,200 |
| Pretrained resetting final normalization to initial | 0/5 | 313 /384 /3,200 |

The **pretrained model's coverage was only 512/3,200 (16%)**. Its `447/512` conditional accuracy (~87.3%) is not a success on the 3,200 requested queries. Scratch covered 2,432/3,200 (76%) and answered 2,308 correctly, although it completed only one of five chains. The scratch+pretrained-final-normalization arm completed two seeds, but this is an **exploratory finding among 10 arms**, not a statistically established gain.

The strict predeclared transfer gate required >=4/5 complete pretrained chains and >=95% pooled accuracy with full coverage: **FAIL**. The strict localization gate required a scratch group to degrade skill acquisition and the matching reverse reset to rescue pretrained skill acquisition on >=4/5 seeds; no group met this requirement: **NO_SINGLE_GROUP_CAUSAL_LOCALIZATION**. In particular all four reverse reset arms failed all five chains. The fact that full pretrained weights underperform original initialization does **not** establish that knowledge is generally harmful, nor that any one source layer alone causes the difference.

## Resource, causality and retention interpretation

Per seed, AGENT pretraining required **200 optimizer steps ×32 =6,400 old-label gradient presentations**, 256 unique source-train labels and 96 validation labels. Every factor arm received **300 steps ×64 =19,200 action-labelled factor-loss gradient presentations** using **512 distinct intervention triples** and up to 6×8=48 current-task labels for the engineered affine rule fit. Transplant and pretrained arms owe the old-source pretraining investment; the entirely scratch arm does not. All factor arms used the **same** new-skill optimizer step and action-label budget; no lower marginal cost or total compute advantage was demonstrated. Group swaps carry the same rank-4/new-head capacity, but they change the latent representation and may break cross-layer coadaptation.

All original AGENT source weights and original pointer-route parameters remained byte-identical through the factor tasks; every original AGENT heldout correct prediction remained correct **only because the original source wasn't modified**. This is preservation through isolated inference paths, **not** learning new skills in a plastic shared Transformer without forgetting. No old AGENT labels appeared in new factor-optimizer gradients. Intervention identities were supervised and the downstream GF(2) hypothesis space was engineered; no claim of learned natural-language meanings or unrestricted composition is supported.

## Decision for the next experiment (V46)

Do **not** spend the next experiment randomly trying more LoRA ranks or blaming a single layer. Test whether factor acquisition improves with **verifier-guided contrastive outcomes** rather than only an action-ID invariance objective. The objective should supply one trustworthy supervised factor-change/equivalence signal per intervention and explicitly charge this additional supervision. Compare: (A) pretrained native + low-rank update; (B) scratch native + identical update; (C) frozen native with learned factor head; (D) negative control with scrambled outcome feedback. Pre-register a matched total-label and optimizer-step budget and an old-skill retention gate; include held-out factor configurations and a non-affine rule that can be refused. Prior AGENT knowledge counts as useful only if transfer beats scratch under the **same cumulative resources** or demonstrably lowers *marginal* cost while retaining old correct behavior.

Further model-inspired methods such as verifier feedback, contrastive representation learning, and interference-aware parameter updates are independently motivated by public machine-learning research, but their use here is a **testable hypothesis**, not a claim that GPT's undisclosed internals have been reproduced.

**No V46 training result is claimed. Keep PR #26 draft/unmerged.**
