# Mentra V34 — independent five-seed skill-equivalence routing adjudication

**2026-11-10. Verdict: SUPERVISED_REPEATED_SKILL_REUSE_PASS; NO_ADDITIONAL_FORGETTING_BY_STRUCTURAL_ISOLATION; TRAINING_STEPS_AND_ADAPTER_CAPACITY_SAVED; GENUINELY_NEW_SKILL_EFFICIENCY_UNCHANGED; UNOBSERVED_TRUTH_SHIFT_SAFETY_FAIL; UNSEEN_SURFACE_GENERALIZATION_INCOMPLETE; COMPLETED_WITH_INFRASTRUCTURE_DEVIATION.** Draft PR #26, no merge, earlier frozen Foundation findings unchanged.

## Prospective lock and protocol compliance

The exact new source and new tests were committed **before reserved training**, then remotely read back at prereg commit **`1d06ad135ca35980d16c5aec93e96a7b4740a1b8`**, with **6/6 source/test Git blob SHA-1 values matched** and prereg protocol blob verified. **30/30 scoped local tests passed again after the lock**, combining 15 original V33 and 15 new V34 tests, before reserved work. The complete original GitHub repository CI has **not** been executed in this isolated workspace.

Exactly **five independent registered native model seeds 56401–56405**, each with three matched policy arms, completed with **15 full learner records and 165 task stages**. All raw per-seed results were saved and audited: correct registered task sequence and seed; identical current 256 train+96 validation+128 heldout pair partitions per arm; all 11 stages present; every old route hash unchanged; native model hash frozen after the first skill; zero old task labels replayed in later gradients; no future truth read by the router. No seed or record was substituted or omitted.

**Execution deviation:** An initial monolithic fresh invocation was interrupted by an execution limit before output was written; log was empty. The same locked functions/configuration were then run per seed without hyperparameter changes. One batch successfully saved seeds 56402–56404 but was interrupted while entering 56405 without a persisted record; the complete 56405 sequence was run separately. Accordingly, some registered seed training may have been attempted before successful persisted per-seed runs, and these calls must **not** be described as strict single-execution or additional independent replications. The prospective method, code, data generators, seeds and gates were untouched. This is **COMPLETED_WITH_INFRASTRUCTURE_DEVIATION**, not a flawless run-once audit.

## Model and matched comparisons

The synthetic grammar has eight **known** noun tokens, four **known** verbs, active/passive, tense and polarity markers. The neural model has a hard-coded five-slot copy pointer and an external routed task ID. The native 8,232-parameter Transformer updates only for initial AGENT training, then is frozen forever. Each genuinely new extraction skill trains a new 624-parameter adapter for exactly **240 AdamW steps ×32 label presentations**. The 11-task sequence deliberately contains **7 unique input-output functions** and 4 repeats with changed query tokens. The model **masks the query token**, so repeat detection is entirely a supervised label-equivalence check over current examples, NOT understanding a newly worded instruction.

The `selective` arm tries every frozen route with the task's **256 current train +96 current validation labels**, requiring ≥96% accuracy on BOTH, and otherwise trains a new adapter. The `always_new` arm trains a new adapter on every task with the *same* labeled data. The `oracle` chooses known duplicate behavior via privileged meaning tags (upper bound only; not a learner). All arms have the same per-stage labeled train+validation data, randomized train stream, heldout directed noun pairs and native base initialization per seed; none replays prior task labeled data into later optimization.

### Five-seed fresh results

| Metric | Selective teacher-label reuse | Always-new baseline | Hidden-meaning oracle |
|---|---:|---:|---:|
| Final heldout correct / possible | **7,040/7,040** | **7,040/7,040** | 7,040/7,040 |
| Immediate-to-final answers forgotten | **0** | **0** | 0 |
| Total allocated 624-param routes | **35** | **55** | 35 |
| New-skill gradient optimizer steps | **8,400** | **13,200** | 8,400 |
| New-skill supervised optimizer presentations | **268,800** | **422,400** | 268,800 |
| Current task train+val labeled checks | 19,360 | 19,360 | 19,360 |
| Correct reuse decisions / eligible repeats | **20/20** | N/A | 20/20 |
| Wrong reuse / task assignments | **0** | N/A | 0 |
| Per-seed actual model parameters | **12,600** | **15,096** | 12,600 |
| Total measured process CPU including assessment | 31.535 s | 42.785 s | 28.823 s |

Each independent native seed individually achieved **1,408/1,408** correct for each of the three arms; `selective` reused exactly four tasks and allocated exactly seven routes, with **zero false reuse**. This clears the prereg gates of ≥17/20 reuses, zero false reuse, ≥6,800/7,040 correct, ≤5 correct-answer drop from baseline, zero post-acquisition loss, ≥4,080 saved optimizer steps and ≥17 saved route slots. Actual savings were **4,800/13,200=36.36%** gradient steps and **20×624=12,480** adapter parameters across five *separately instantiated* seed models. For a single deployed model, it saves **2,496/15,096=16.53%** of its native+adapter parameter slots (12,600 instead of15,096). Per-seed saved updates are **960/2,640**, and supervised *training presentations* saved per seed are **30,720**; **no unique new-task labeled sample cost was eliminated** because 352 current labeled examples are still required for route verification at every stage. The oracle is an inherently privileged control, not an independent proof of discovery.

**Matched-pair inference caveat:** all five seeds benefit from the exact same predesigned four repeated functions, and the no-op reuse action mathematically avoids re-training. A 5/5 sign test would yield two-sided p=0.0625, and the 55 tasks/7,040 predictions are highly correlated. The result demonstrates bounded supervised reuse within a designed finite curriculum; it cannot be generalized to unbounded natural-language skill learning.

## Unknown-language and honesty controls

After training, **without extra gradients or route selection using their labels**, noun positions were substituted with IDs 28–31, which did not occur as training nouns (some did occur as query markers but those query tokens were masked). In the `selective` arm across five seeds, per task /640 potential inputs:

- AGENT 640/640; AGENT_ALIAS 640/640.
- PATIENT **505/640**; PATIENT_ALIAS 505/640.
- FIRST_NOUN **578/640**; SECOND_NOUN 640/640.

Replacing the passive voice marker with never-seen marker 13 resulted in AGENT **612/640**, PATIENT **522/640**, FIRST_NOUN 640/640, SECOND_NOUN 640/640 (aliases mirrored originals). The AGENT/PATIENT failures show that new token and voice/syntax robustness is incomplete. The positive cases remain copy-position behaviors in a synthetic grammar with externally supplied task identities, not language comprehension or semantic reasoning about unseen words.

For the **coherent unobserved truth-shift** negative control, visible current train/validation labels truthfully look like AGENT and the router reuses that old route. Future heldout targets secretly change to FIRST_NOUN. With no future truth revealed before decision, it answered only **332/640** correctly, i.e. **308 confidently wrong**. This failure is information-theoretically unavoidable with identical current evidence unless an additional trusted/time-separated observation is supplied. V34's general truth-detection, stealth drift and adversarial-feedback safety claims are explicitly **FAIL**. A separate undertrained 20-step *development-only* control misrouted FIRST_NOUN because the old AGENT adapter had not learned its intended function; no such false reuse occurred in full-budget fresh seeds.

## Costs, limitations and reproducible evidence

One seed trains seven unique skills at 240 steps/skill instead of eleven, but **each genuinely new skill still costs 240 steps** and allocates 624 more parameters; no falling cost curve for *novel* skill acquisition, no shared native Transformer plasticity after skill1, no fixed-capacity lifelong retention. Every task requires 352 known labeled examples to determine reuse. The continual method here is *frozen base plus frozen individual adapters*, not replay-free preservation of a continuously updated full native Transformer.

Five independent neural initializations, fixed token-pointer grammar, no free-form language and small known lexicon limit applicability. `oracle` is privileged. The recorded process CPU includes model initialization, route checks, training and per-stage heldout scoring, so it is not a normalized cost benchmark. The entire full original repository CI remains unrun.

The **full 319,526-byte fresh UTF-8 JSON**, with all 15 complete learner records and 165 stages, per-stage training/reuse and heldout scores, OOD and shift results, environment and interruption note, has SHA-256 **`bafcfc3665e0633ad1b3a730040ea897adcb04c4a4c7808e39ee6209690f1f93`**. Individual five per-seed files have independently recorded SHA-256 values and are included in the user-facing evidence ZIP, not uploaded as large raw files to the GitHub branch. Development 188,000-byte raw SHA-256 **`a1c830c48a98577f867fa1771af803cc44db518a9bdef54e9325135609d5b8d6`**. GitHub has the complete exact learner source, tests, prereg, concise derived summary and this adjudication.

## Next decision

**Accepted bounded mechanism:** recognize supervised output-equivalent repeated skills and reuse existing frozen neural adapters without forgetting, reducing neural optimizer work and incremental capacity. **Unsolved:** get equivalence signals from less labeled evidence, validate honest future truth, reuse partial shared features for **genuinely novel** skills, adapt the native Transformer itself without destroying older functions, and learn meaningful interpretations of previously unseen word/syntax structures. Next research should prioritize **partial transfer to novel language tasks under a strict current-label budget**, with old-mastered skill retention and fair from-scratch controls; avoid endless synthetic alias repetition. Keep PR #26 draft/unmerged.
