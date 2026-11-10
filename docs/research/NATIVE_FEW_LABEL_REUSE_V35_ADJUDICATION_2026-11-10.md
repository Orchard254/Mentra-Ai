# Mentra V35 — prospective few-label neural skill reuse, final adjudication

**2026-11-10. Verdict: ANNOTATION_ECONOMY_PASS; WITHIN_CURRICULUM_REUSE_AND_RETENTION_PASS; PRIMARY_SAFE_EQUIVALENCE_FAIL; ACTIVE_OVER_RANDOM_FAIL; GENERALIZED_LANGUAGE_OR_TRUST_SAFETY_NOT_ESTABLISHED.** PR #26 remains draft/unmerged. Prior Foundation/V17–V34 evidence, frozen gates and findings are unchanged.

## Integrity and scientific scope

V35's final code was committed as `mentra/active_skill_reuse.py` with SHA-1 Git blob `9a757fe9bc627b14b1ad48025459fa6e0baa25a3`, and tests `tests/test_active_skill_reuse.py` Git blob `5cfc299dde9947d0cb5d452bb1efc6de3d9a3abc`. The five-seed preregistration was committed at **`eaeae6a8d45bae119919e4a4e126f4fc307576e9`**, before any reserved fresh score. All six executable Git blob locks, preregistration presence, exact seed list and draft/unmerged PR state were reread from GitHub before training. The **14/14 new V35 scoped local tests passed again on this exact frozen code**, before the fresh run. A combined V33+V34+V35 suite exceeded the local process timeout before producing a verdict; never call the entire original repository CI or the whole 44-test suite passed here. The prior V33/V34 suites passed in their separate earlier experiments.

Five untouched independent native model initialization seeds **56601–56605** were run as five complete, preregistered single-seed invocations. All **30/30 model-arm records and 330/330 skill stages** are present. No seed substitution, dropped result, post-fresh code or threshold change, or reported interrupted reserved-seed rerun. Each arm has the same **11 predefined toy-language task sequence** with 7 distinct functions and 4 deliberate repetitions, balanced train/val/heldout noun-pair splits, the same 240-step×32 supervised training scheme for genuinely new adapters, and **7,040 heldout questions per arm**. Every previously learned adapter weight digest and the native MentraLM Transformer digest after the first task remained unchanged, including after later tasks; no prior labeled task examples were replayed during new-task optimization. Task semantics/alias truth live in teacher and audit code, not the router. Complete stage-by-stage scores and exact routes are preserved in the raw evidence.

The model is a native 8,232-param `MentraLM` trained only on AGENT skill 1 and **frozen thereafter**, plus 624-param adapters allocated for each genuinely new task. The answer-pointer slots and explicit task-stage routing are architecturally provided. This is supervised **recognition of behaviorally equivalent existing functions**, NOT discovering task meanings, real natural-language understanding, genuine shared native Transformer continual learning, or zero-label transfer.

## Complete fresh five-seed results

All figures pooled across five **independent native model initialization seeds**; each arm's 7,040 heldout answers and 55 task stages are correlated within those units. Every arm had **7,040/7,040** final correct and **zero acquisition-to-final forgetting** in the ordinary curriculum.

| Arm | Correct /7,040 | Reused repeated skills /20 | Main current-task labels | Optimizer steps | Allocated adapter routes | Actual below-96%-quality accepted | Rare new-rule false reuse /5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original full352 | 7,040 | 20 | 19,360 | 8,400 | 35 | 0 | **0** |
| Random32 | 7,040 | 20 | **12,960** | 8,400 | 35 | 0 | **0** |
| **Disagreement32** | **7,040** | **20** | **12,960** | **8,400** | **35** | **0** | **1** |
| Random16 | 7,040 | 20 | 12,640 | 8,400 | 35 | 0 | **1** |
| Disagreement16 | 7,040 | 20 | 12,640 | 8,400 | 35 | 0 | **2** |
| Always new | 7,040 | 0 | 19,360 | 13,200 | 55 | — | — |

The 32-label methods requested **6,400 fewer** *main-curriculum* unique current labels than full352: 12,960 instead of 19,360, a **33.06% reduction**. On the **20 reused skill stages alone**, verification fell from 20×352=**7,040** to 20×32=**640** current labels, a **90.91% reduction for repeated-skill verification**. All **35 genuinely new task stages** across five seeds still consumed 35×352=**12,320** labels and 35×240=**8,400** optimizer steps; this result does NOT reduce the example requirement for previously unseen skills. The 4,800 steps avoided versus always-new exactly reproduce the older V34 ability to avoid retraining repeated tasks; **V35's new finding is lower verification annotation**, not more learned skill families.

Per deployed model there are 8,232 shared native Transformer parameters plus seven private 624-parameter adapters = **12,600 weights**, compared with always-new's eleven adapters and **15,096** total weights. Full352, random32, disagreement32, random16, and disagreement16 all allocate seven private routes per fresh seed. Extra unlabeled scans of old adapters and model compute are not equal across methods; annotation savings must not be translated into unmeasured inference or wall-clock savings. Measured total process CPU for five seed/model runs: full352 **31.70 s**, random32 **28.83 s**, disagreement32 **29.71 s**, random16 **29.01 s**, disagreement16 **29.26 s**, always-new **41.04 s**. These non-blinded CPU numbers are not a controlled hardware performance comparison.

## Why PRIMARY SAFETY FAILS despite perfect ordinary curriculum accuracy

The separate, prospectively declared hidden **rare grammatical exception** task is AGENT *except* when (passive voice AND verb∈{2,3} AND negated AND past), in which case the correct answer is FIRST_NOUN. The teacher function is never given to the learner, only to a label oracle and post-hoc evaluator. It is **genuinely different** from AGENT and from the seven stored task functions. This diagnostic has its own separately charged current-task teacher queries and unused future test inputs; it does not alter any learned weights or main-curriculum outcomes.

- On fresh seed **56601**, **disagreement32** requested all **32** labels but missed every distinguishing exception, then **confidently reused AGENT**. If deployed on the heldout rare-rule task it would answer **123/128** correctly and **5/128 incorrectly**. The full352 check on the *same seed* observed **20** distinguishing train+validation examples and rejected reuse. `random32` also found evidence to reject after **two** queries. This is a direct **primary preregistered zero-false-reuse safety gate failure**.
- On seed **56603**, both `disagreement16` and `random16` falsely reused the AGENT route, yielding 123/128 correct and 5 wrong if that route were used. On **56605**, `disagreement16` alone falsely reused, 122/128 correct and 6 wrong. These 16-label controls have **3 total** false near-match decisions over 10 seed-arm probes. Their development evidence had already shown one undertrained-adapter acceptance on both 16-label arms, and one additional rare-rule false match on disagreement16. Do not discard those development failures because no subthreshold reuse appeared in the fresh ordinary curriculum.
- `full352` and `random32` rejected this particular rare rule in all five seeds. That observation is **not** proof of general safety of random selection; an unqueried counterexample or later coherent truth shift remains observationally indistinguishable. Prior V34 future-label-shift test recorded **308 confidently wrong of 640**; that unrelated result remains unchanged and was not secretly used for V35 routing.

The auxiliary rare-rule diagnostic label requests were counted **separately**: full352 **1,760**, random32 **55**, disagreement32 **114**, random16 **50**, disagreement16 **51**. Total study annotation cost must include these auxiliary probes if they are considered deployment-like requests; the primary efficiency comparison explicitly measures the original 11-skill curriculum and displays diagnostic budgets separately. A false reuse under a hidden new task cannot be concealed by high average ordinary-task accuracy.

## Prospective gate-by-gate decision

1. **Source integrity PASS:** code/protocol locks on PR reread before scoring, no code changes after fresh lock; 14/14 new local scoped tests PASS. Full original repository CI **NOT RUN**.
2. **Completeness PASS:** exact 5 seeds×6 arms×11 stages=330 stage records. Per-seed JSON hashes verified by local read-only `verify_v35_evidence.py`, no excluded failures.
3. **PRIMARY functional safety FAIL:** `disagreement32` had zero wrong reuse on the *engineered ordinary 11-task curriculum* and zero below-threshold old adapters, **BUT one false equivalence** on the fixed novel rare-rule control (seed56601). All conjuncts required; any false rare match fails the primary gate.
4. **PRIMARY heldout quality/retention PASS:** 7,040/7,040 and no degradation vs full352, zero structural forgetting.
5. **PRIMARY annotation economy PASS:** 12,960 unique main-task current labels <=80% of 19,360; **33.06% saved**. Training cost for truly new skills unchanged.
6. **Reuse utility PASS:** 20/20 eligible repeats retained; no mistaken route identity on two genuinely new FIRST_NOUN/SECOND_NOUN tasks. Adapter count 35 versus 55 always-new; all previously learned route weights frozen.
7. **ACTIVE-versus-RANDOM SUPERIORITY FAIL:** zero heldout improvement, zero paired native seed wins over random32, equal primary label budget, and disagreement32 **one additional rare-rule false match** vs random32. This is evidence *against* claiming an information-gain advantage for the current heuristic.
8. **16-label caution FAIL:** rare-rule false matches and prior development subthreshold route acceptance remain; do not call 16 labels sufficient to guarantee correct function matching.
9. **Unknown vocabulary/grammar, dishonest teacher and future drift NOT SOLVED:** neither hard vocabulary transfer nor natural-language task interpretation is established. V34's negative OOD/truth-shift findings remain in force. Finite current label requests cannot guarantee truth on never checked inputs.
10. **Decreasing marginal new-skill cost NOT SHOWN:** each genuinely new adapter still consumes exactly 240 optimizer steps and 352 distinct current task annotations. Only repeated-skill verification costs fell.

## Provenance and resource summary

The complete **760,012-byte** UTF-8 fresh raw JSON, consisting of **30 full model records with 330 stage histories**, has SHA-256 **`58af5d5d7610ff44f70ed0bf878db656772720452766843aa0a5af08fddf9a7c`**. It is in the user-facing V35 evidence ZIP, with five individually checksummed seed files, complete three-seed development raw JSON (448,622 bytes, SHA256 `cfbb505669283593758f89122a38c7dd405329e642e21beeda9cb7959ab153f3`), the exact tested sources, standalone 14-test log, original Git blob locks, and an immutable read-only audit verifier. **Raw files are not falsely claimed as committed GitHub blobs**; GitHub receives this adjudication, source/tests, prereg and compact result summary with raw digests.

The entire six-arm five-seed fresh study used **55,200 native/adapter AdamW optimizer steps** and **1,766,400 current-task training-label presentations across six separately trained model arms**, counting identical task data independently per arm. These are study-wide repeated presentations, not 1,766,400 unique newly annotated sentences; main-curriculum annotation requests sum to **89,920 across the six evaluated arms**, with separate rare-rule audit labels above. The hypothesis-checking engine reads prior adapter predictions on unlabeled current examples, so GPU/CPU query costs and stored adapter routing metadata remain genuine resource expenditures.

## Next falsifiable engineering question

V35's failure is an **identifiability/coverage** issue: several short label sets fit AGENT but do not test the grammatical region where the new rule differs. V36 should consider a *risk-calibrated* verification procedure with adaptive validation coverage, an explicit uncertain/abstain option and a held-back trusted validation split not reused for learning—under a strict total label budget and a new fresh-seed protocol. It must benchmark this rare exception and additional unseen classes against random and full-check baselines, and treat refusal to reuse as a real annotation/training cost. Do **not** claim the unsolved long-term objective of stable/plastic shared native Transformer updates with lifelong new-skill efficiency has been met.

**PR #26 stays draft and unmerged.**
