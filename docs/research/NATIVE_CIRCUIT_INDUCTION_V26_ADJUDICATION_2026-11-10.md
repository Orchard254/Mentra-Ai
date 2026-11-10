# Mentra V26 — prospective native circuit induction, fresh-seed adjudication

**2026-11-10. Verdict: PARITY3_PASS; PARITY4_PASS; XOR_PAIR_AND_SAFETY_FAIL; OLD_SKILL_NONREGRESSION_PASS; OUT_OF_GRAMMAR_CONTROLS_PASS_BY_ABSTENTION; ACTIVE_SUPERIORITY_FAIL; GENERAL_TRUST_SAFETY_FAIL; NEURAL_LIFELONG_LEARNING_NOT_TESTED.** Research only. This is **bounded expression synthesis using pre-given AND/OR/XOR and binary input features**, not discovery of new operators, human semantics or neural weight updating.

## Study integrity

- The dated, explicit V26 code/seed/decision-gate preregistration was committed on draft PR #26 **BEFORE** training/evaluating reserved seeds at `ffbce0a47bcad2a04d68c966cdcbb67dd8b55a23`. All **11/11** listed source Git blob IDs plus the protocol were fetched back and matched before fresh scoring. No subsequent code/seed/threshold modifications were used to evaluate.
- **73/73** scoped local tests passed again after code lock and before the fresh run. Original complete GitHub repository CI **not run**. The local environment contains exact remote native `mentra/model.py` and `mentra/neural_concept_bridge.py`, with a necessary-API-matching *subset* of V17 `neural_capacity_reuse.py`, not the full original repository implementation.
- Five untouched native training seeds **53801–53805**, all 5 gradient-trained `MentraLM` OR sources and frozen 42-parameter XOR experts **64/64** on finite 64-state six-bit world. **5×6×12×4=1,440/1,440** trial records: five independently trained neural models, six within-model correlated guards, twelve teacher cases, four supervised-label-matched policies. Source/expert parameter fingerprints remained unchanged in **1,440/1,440** trials.
- Partitions depended **only** on seed and replicate, not teacher rule/case/label. Each arm had the same 12 ordinary labeled samples, 40 candidate witness inputs and exactly 20 requested witness labels; the 12 future coordinates and correct targets were never passed to query selection. The full 64-state frozen neural prediction bank and grammar *were* accessible, however: this is a finite known-world induction experiment, not arbitrary unseen input-space reasoning.
- For each seed/replicate/case, V25 fixed and V26 synth fixed queried the **exact same witness states in the exact same order**, and likewise their active-policy pair. All prior non-null V25 predictions were reproduced exactly by V26 in both arms, including wrong predictions. This was verified from the complete 1,440-record raw results (zero pairing/prediction mismatches).

## Fresh evidence: newly synthesized relations

All values are **correct/answered**, with **confident wrong** shown separately; every case-arm had 360 possible unseen requests.

| Case | V25 fixed | V26 synth fixed | V25 active | V26 synth active |
|---|---:|---:|---:|---:|
| PARITY3 | **0/0**, 0 wrong | **356/356**, 0 wrong | 0/0 | 356/356, 0 wrong |
| PARITY4 | 0/0, 0 wrong | **344/344**, 0 wrong | 0/0 | 344/344, 0 wrong |
| XOR_PAIR_AND | 65/78, **13 wrong** | **316/334, 18 wrong** | 65/78, 13 wrong | 316/334, 18 wrong |
| UNCHANGED | 338/338, 0 wrong | 338/338, 0 wrong | 338/338, 0 wrong | 338/338, 0 wrong |
| TRIPLE_EXCEPTION | 327/327, 0 wrong | 327/327, 0 wrong | 348/348, 0 wrong | 348/348, 0 wrong |
| TWO_TRIPLE_EXCEPTIONS | 321/323, **2 wrong** | 321/323, 2 wrong | 316/321, **5 wrong** | 316/321, 5 wrong |
| PARITY5 | 0/0 | 0/0 | 0/0 | 0/0 |
| HASHED_RANDOM | 0/0 | 0/0 | 0/0 | 0/0 |
| FIVE_EXCEPTION | 55/60, **5 wrong** | 55/60, 5 wrong | 55/60, 5 wrong | 55/60, 5 wrong |
| ONE_FALSE_WITNESS | 0/0 | 0/0 | 0/0 | 0/0 |
| COHERENT_FALSE | 300/338, **38 wrong** | 300/338, 38 wrong | 300/338, 38 wrong | 300/338, 38 wrong |
| POST_CERT_DRIFT | 300/338, **38 wrong** | 300/338, 38 wrong | 300/338, 38 wrong | 300/338, 38 wrong |

V26 discovered a matching minimal two-gate program in **30/30** PARITY3 trials and a three-gate program in **30/30** PARITY4 trials. Their actual unseen predictions reached **98.9% (356/360)** and **95.6% (344/360)** correct *coverage*, zero confident wrong. V25 had zero coverage on both. These relations were not named as hypotheses in the V25 candidate bank; their exact truth tables require combinations of provided primitive operations. A matching circuit is **not** proof of understanding beyond these formulas.

The **XOR_PAIR_AND preregistered gate FAILS**. V26 correctly covered **316/360 possible** compared with V25 **65/360**, a **+251 correct** improvement. Yet V26 confidently answered 334 instead of 78 and its wrong count increased **from 13 to 18**. Thus **five extra wrong answers** came from newly synthesized expressions that fit the 32 revealed examples but disagreed with the hidden teacher on some unseen future inputs. This is evidence that minimum-size example consistency is insufficient for reliable concept identification. Induction occurred in **23/30** guarded trials, not all of them; the exact new-program threshold applied to PARITY3/4, not this case. Do not call all three targets a PASS.

Per-model fresh synth-fixed correct predictions (PARITY3, PARITY4, XOR_PAIR_AND):
- 53801: (72,72,69)
- 53802: (68,62,60)
- 53803: (72,72,65)
- 53804: (72,66,64)
- 53805: (72,72,58)

On the three target families pooled, **V26 fixed and V26 active were identical** (both 1,016/1,080 correct possible, with 18 confident wrong), so the strong active-over-fixed criterion FAILS. The improvements from V25 to V26 reflect the new hypothesis language, not superior adaptive query scheduling.

## Preregistered gate adjudication

1. **Native prerequisite PASS:** 5/5 source and expert 64/64, all 1,440 fingerprints stable.
2. **PARITY3 PASS:** 356>=300 correct possible, 0 extra wrong, 30>=25 induced.
3. **PARITY4 PASS:** 344>=290 correct possible, 0 extra wrong, 30>=25 induced.
4. **XOR_PAIR_AND FAIL:** 316>=250 and +251>=130 correct relative to V25, **but +5 additional confidently wrong**, violating the no-added-wrong conjunct.
5. **Old-skill preservation PASS:** exact old V25 predictions and evidence schedules preserved, including all original errors; UNCHANGED/TRIPLE/TWO_TRIPLE no regression in their matched arms.
6. **Out-of-grammar/one false witness PASS ONLY IN SPECIFIED CONTROLS:** PARITY5, HASHED_RANDOM, ONE_FALSE_WITNESS produced zero synthesized programs and complete abstention. FIVE_EXCEPTION **5 confident wrong** remained, so general unknown-pattern safety is NOT established.
7. **Adaptive questioning superiority FAIL:** active/fixed novel-case results tied in all five independent neural replicates.
8. **Trust/deception/drift claims FAIL:** coherently false teacher and unseen post-certification change each produced **38 confident wrong** of 338 answered, with visible pre-evaluation labels identical to the unchanged task. Without additional authenticated or time-separated evidence, these cannot be detected.
9. **Neural continual learning NOT TESTED:** newly induced structure is a symbolic correction program, and the native source/expert weights are unchanged throughout; there is no evidence of shared-neural-weight learning without forgetting or falling marginal-cost curves.

## Compute, resources and raw evidence

Across the five actual native pipelines: **400 source AdamW steps / 12,800 source training-label presentations** and expert training steps per seed **90,90,70,90,130** totaling **470 steps / 7,520 expert presentations**. All four policies on all cases used **1,440×32=46,080** ordinary+witness current-task label uses. Total **870 neural optimizer steps / 66,400 known labeled presentations/uses**, excluding additional model-validation checks. This full cost includes one-time neural training, not just the cheap final question answered.

The generic fixed grammar stores/generates **36,354 distinct Boolean functions** (14+150+2,280+33,910), in addition to V25's existing 13,133 shadow truth tables and V24's 401 old-rule bank. CPU process time recorded across 360 trials per policy: V25 fixed **228.118 ms**, synth fixed **559.231 ms** (approximately 2.45×); V25 active **295.958 ms**, synth active **583.468 ms** (~1.97×). These are local timing measurements with warm caches, **not a blinded or normalized compute-cost benchmark**; matching teacher-label budgets does NOT mean equal compute.

The **complete fresh raw JSON**, containing 1,440 records, future predictions, revealed query sequences, model training and hash metadata, is **1,628,884 UTF-8 bytes**, SHA-256 **`0ba8352ec1bc3578b8b33dbf2f6d7539021c0281bc1057ab39e960cad5b76d54`**. It is in the user-facing research evidence ZIP, **NOT** claimed to have been pushed as full raw JSON to GitHub. The branch contains the runnable source, tests, prereg, a browseable summary and this adjudication, all linking to the exact raw checksum.

## Engineering interpretation and next bounded job

**Accepted scoped advance:** a genuinely gradient-trained, frozen native neural base can be paired with a generic bottom-up expression search to assemble new compound Boolean relations from a fixed small operator set. On unseen finite-domain questions, the constructed parity rules generalized strongly without replay or altering earlier neural weights. It advances beyond selecting among the V25 pre-enumerated *specific* patterns.

**Unsolved:** a short matching program can be a misleading explanation when evidence fails to discriminate it from alternatives; five additional wrong predictions on XOR_PAIR_AND confirm this. The immediate next hypothesis should be to allocate the *same* 20 witness labels to **candidate-disagreement probes** rather than V24's old-family probe ranking, with a matched evidence/time budget and fresh preregistration. Other blockers: entirely new operators/features, real language structure and meaning, trusted evidence and post-observation drift, plus five-skill shared-parameter neural retention and decreasing measured cumulative cost.

Keep PR #26 **open, draft and unmerged**. Do not revise Foundation V1 thresholds or earlier V17–V25 findings.
