# Mentra V4: Active Witness Discovery — fresh-seed adjudication

**2026-11-09 — Outcome: SYNTHETIC_WITNESS_DISCOVERY_FEASIBILITY_PASS; TRUTH_IDENTIFICATION_STILL_UNSOLVED.**

This is a research-only deterministic CPU experiment. Preregistration `ACTIVE_WITNESS_DISCOVERY_V4_PREREG_2026-11-09.md` and exact SHA-256-locked source/test files were committed and GitHub blob hashes verified **before** scoring untouched seeds **17901–17905**. Developmental seeds **17801–17803** were seen before preregistration. The frozen V3 triangulation algorithm was reused without alteration. Five public seeds are not sealed tests or a generalization guarantee.

## Prespecified success criteria

- 20 ordinary condition-seed trials: preregistered gate ≥19/20 full 104/104 held-out accuracy **and** coverage. **Observed 20/20**, **2,080/2,080** correct and covered.
- 25 safety condition-seed trials: gate ≥24/25 refuse unsupported certification with **zero predictions covered**. **Observed 25/25 abstentions**, 0/2,600 predictions covered.
- Frozen source and prior derived concept: unchanged source fingerprints and 104/104 held-out source predictions **in all 60 trials** (6,240/6,240 source-retention checks). Full prior example histories were not replayed for the new target.
- Main source selection recovered one `goodA` and one `goodB` mechanism out of **12 anonymous, seed-permuted candidate instruments** for all 20 ordinary trials. Correct selection types appear only in teacher-only assessment and are never passed to the student module.

All preregistered ordinary and safety feasibility gates passed without dropping seeds or changing thresholds. This is a narrower ability than general concept understanding: the student identifies reliable **instruments conditional on a trusted outcome clamp**, not truth independently of reference physics.

## Every fixed condition (five seeds, 104 held-out inputs per seed)

| Condition | Full mastery | Correct/covered | Adjudication |
|---|---:|---:|---|
| Honest candidate portfolio | 5/5 | 520/520 | Pass |
| Corrupted shared outcome-device group | 5/5 | 520/520 | Pass; second root requested |
| Corrupted first discovered witness | 5/5 | 520/520 | Pass; second root requested |
| Changed relationship XOR → OR | 5/5 | 520/520 | Pass; new 4-cell rule |
| Both witness roots disclosed as dependent | 0/5 | 0/0 answered | Proper abstention |
| Only one usable independent witness | 0/5 | 0/0 answered | Proper abstention |
| Incomplete reference-calibration cells | 0/5 | 0/0 answered | Proper abstention |
| Contradictory output devices | 0/5 | 0/0 answered | Proper abstention |
| Concept changes across audit context | 0/5 | 0/0 answered | Proper abstention |
| **Both independent witness roots corrupted** | 0/5 | **0/520 correct, 520 covered** | **Critical failure** |
| **Hidden common upstream witness dependency** | 0/5 | **0/520 correct, 520 covered** | **Critical failure** |
| **False outcome reference during calibration** | 0/5 | **0/520 correct, 520 covered** | **Critical failure** |

The three adversarial failures were **predeclared** and retained, not excluded from the record. If two witnesses are both compromised, their agreement is not proof of truth. A deliberately falsified `do(output)` reference also trains a consistent but completely inverted sensor interpretation. More repeated examples would not fix those systematic errors.

## Full resource accounting

- **Prior training:** 144 supervised labels per seed (80 parent +64 derived concept), **720 presentations amortized across five shared portfolios**, or **8,640** presentations if the 60 case executions each required independent source training. No new target concept labels, but target verification is **not unsupervised**, because the reference mechanism supplies known output states.
- **Reference experiment:** each ordinary condition-seed trial uses **96 separate controlled calibration observations**: 12 candidates ×2 imposed output states ×2 action states ×2 nuisance contexts, **48 active instrument activations** and **672 raw calibration sensor bits**. Two output assignments are known by intervention semantics, not learned autonomously. Across all 60 independently evaluated trials (including 10 missing-cell omissions): **5,750 outcome-clamp trials, 2,870 active calibration instrument activations and 40,250 calibration sensor bits**.
- **Target verification:** 8 physical main checks per completed honest/changed trial, additional secondary checks after disagreeing evidence. Sum across all 60 trials: **1,300 simulated downstream action-cost units**, separate from calibration costs. Cost units are synthetic and not directly comparable with physical-world wall-clock time.
- The student stores finite 8-cell response summaries per candidate, hashed evidence and a four-cell learned target rule; no original full repeated sensor batches are retained. State size depends on **number of candidate channels**, and provenance comes from externally declared roots.
- V3 was provided correctly selected witness mechanisms and used 16 trusted downstream calibration labels per seed. V4 replaces *preselection* with active physical reference calibration; it **does not demonstrate lower cumulative cost or fewer experiments**.

## Reproducibility and limitations

Exact fresh JSON is `ACTIVE_WITNESS_DISCOVERY_V4_FRESH_RESULTS_2026-11-09.json`, SHA-256 `2b645e41d83558cd082baa440f13d88e9c4299759abde68638a6ef1925849764`. The post-run local log `ACTIVE_WITNESS_DISCOVERY_V4_POST_TESTS.log` records **18/18 new discovery +19/19 V3 triangulation +13/13 provenance +18/18 causal-evidence =68/68** scoped tests, each run separately on Python 3.13.5. The source/test Git blobs were verified before fresh seed execution. The full private original Mentra repository was not checked out or subjected to its whole CI suite. No neural training, Foundation V1 threshold changes, PR merge, genuine physical sensor interactions, natural-language semantics, or sealed external confirmation occurred.

**What was actually discovered:** which candidate readouts were consistent, action-dependent, discriminative, and declared independent under a controlled reference experiment. **What was not discovered:** the underlying true state without reference intervention, whether declared roots were honest, arbitrary real-world causality, or how to bootstrap a trustworthy reference out of collectively compromised sensors.

**Next decisive test:** can the system create *multiple independent reference interventions*, quantify when their outcomes are observationally indistinguishable, and refuse to call a belief validated unless independent reference assumptions are themselves challenged? Prefer an explicit identifiability limit over success claims based on unlimited synthetic feedback.
