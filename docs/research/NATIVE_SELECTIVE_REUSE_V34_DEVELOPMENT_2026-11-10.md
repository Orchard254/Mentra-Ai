# Mentra V34 — supervised neural skill equivalence, development only

**2026-11-10, exploratory only.** Research branch on draft PR #26; no changes to V33/Fundation frozen studies. V34 asks a specific practical question: if the new task is **functionally equivalent** to a previously learned synthetic-language extraction skill, can the learner identify that equivalence using only the **new task's own labeled observations**, then reuse the already frozen neural adapter rather than allocate and train another copy?

## Protocol and bounds

One native `MentraLM` Transformer (8,232 parameters) is trained with the first skill, then **frozen permanently**. All subsequent tasks train one 624-param adapter (linear key map + learned query) only when necessary. Old adapters are never optimized again. The model architecture includes an explicit external skill ID/router and an architectural answer-copy pointer over the five existing input slots. This is **not** autonomous natural-language instruction understanding, not free-form language generation, not shared-Transformer continual plasticity, and not unsupervised discovery of new word meanings.

Eleven tasks, in order: AGENT, PATIENT, ACTION, POLARITY, TENSE, AGENT_ALIAS, FIRST_NOUN, ACTION_ALIAS, SECOND_NOUN, TENSE_ALIAS, PATIENT_ALIAS. Four aliases have intentionally identical label functions to an earlier task despite a changed ignored query marker; FIRST_NOUN and SECOND_NOUN are genuinely distinct new output functions (they differ from agent/patient on passive voice). Thus there are **seven unique functions**, four opportunities for correct reuse.

One seed-only 32/8/16 directed noun-pair split underlies 256 train, 96 validation, 128 heldout sentences per task. All eight **known noun words**, four verbs and both voice forms occur in training; only **directed noun combinations** are held out from model-fitting. Each new task supplies exactly the same 256 training+96 validation labels to every arm, including the always-new baseline. A `selective` learner independently scores all prior frozen adapter routes using all 352 **current task** labels and reuses a route only if accuracy on training **and** validation each reaches ≥96%. The input task ID is not used to choose which prior route; teacher labels are. Reuse costs 0 new gradient steps, but **352 supervised current-task labels are still required** for validation; this does not show zero-shot or label-free acquisition. The `always_new` arm ignores reuse and trains 240 AdamW steps×32 current-task presentations per stage. The `oracle` arm knows hidden equivalence tags; it is an unfair upper bound for routing mistakes and **not** a viable learning algorithm.

All new adapters train exactly 240 steps regardless of when current validation mastery is reached. Old labeled example rows are not used as optimizer input on later skills. Later past-skill heldout evaluation is assessment only. Identical adapter initialization and new-task minibatch stream are fixed by seed+stage, so paired arms differ only in whether an earlier route is reused. The native Transformer remains frozen after skill one in *every arm*. The original V33 `NativePointer` grammar and model source files are unchanged.

## Actually executed development results

Development seeds **56301–56303**, three independent initial native Transformers, three arms each: nine completed model/route sequences and **99 stages**. **30/30 scoped tests passed** (15 original V33, 15 new V34) using local Python/PyTorch CPU. The original complete private repository CI has **not** run.

| Arm | Correct out of 4,224 heldout task-questions | Frozen neural routes allocated | Training steps | Current-task optimizer presentations | Old answers forgotten | Wrong reuse |
|---|---:|---:|---:|---:|---:|---:|
| Selective label-based reuse | **4,223** | **21** | **5,040** | **161,280** | **0** | **0** |
| Always allocate and train | 4,223 | 33 | 7,920 | 253,440 | 0 | N/A |
| Hidden-meaning oracle | 4,223 | 21 | 5,040 | 161,280 | 0 | 0 |

Per seed, selective allocated exactly **7**, not 11, private adapters, reusing **4** previous routes with zero false matches at the full 240-step training budget; all 11 stages accounted for. Saved **960/2,640=36.4%** gradient steps and 30,720 repeated training presentations per seed at the same heldout accuracy. Model allocation was **12,600** scalar parameters with reuse vs **15,096** without (saves 2,496 = 16.5% of always-new parameters). Real model capacity grows with unique new skills (624 new params each), so unlimited learning at fixed parameter count is not achieved. The current task's 352 train+validation label checks were equal in both arms (3,872 per run), a major supervision cost. Local aggregate process CPU in development: selective 17.94s, always-new 25.08s, oracle 16.42s; not independent normalized benchmarking.

**Failure controls:** An undertrained 20-step old adapter can be wrongly reused for FIRST_NOUN because it has learned a mistaken simple position behavior rather than AGENT; a dedicated regression test retains this false-reuse failure. Separately, a deceptive *unobserved* truth change that provides AGENT labels during verification but FIRST_NOUN truth on future heldout requests is information-theoretically indistinguishable from an ordinary AGENT reuse request. The test selected the old route and answered only **73, 67, 67 /128** correctly across development seeds. No claim of coherent-lie, distribution-shift or true-skill provenance safety.

**Limited novel-surface diagnostic:** Unseen noun token IDs 28–31 substituted in noun positions produced 128/128 AGENT pointer-location predictions in each development seed. However the unseen alternate passive voice marker token 13 gave **128,67,96 /128** AGENT answers (highly variable). These tests use a strongly prewired copy-from-position architecture and an external router, so they do **not** establish understanding of unseen natural words or grammar; marker 13 has no training semantics.

Exact development raw UTF-8 JSON **188,000 bytes**, SHA-256 **`a1c830c48a98577f867fa1771af803cc44db518a9bdef54e9325135609d5b8d6`**. Complete raw trial/stage records are in the conversation evidence artifact; this development report is the GitHub browseable overview.

## Next independent gate

Before touching fresh seeds, commit the code/tests and a fixed protocol for **56401–56405**, read back source blobs, and rerun the 30 scoped tests. Require correct reuse on aliases, allocation on truly new functions, no incorrect route match, exact equal-supervision baseline, final accuracy preservation, and compute/parameter savings. Report test-time OOD and coherent-shift failures explicitly. A fresh pass is a **supervised equivalence-routing** result, not a breakthrough in shared native-Transformer plasticity or diminishing unique-example costs. Keep PR #26 draft/unmerged.
