# Mentra V33 — native compositional-language continual learning (development only)

**2026-11-10; exploratory, not a preregistered fresh-seed result.** This is a deliberately small *synthetic* language diagnostic. It does **not** demonstrate natural-language understanding, open-ended relational discovery, or decreasing marginal neural-learning cost. The V28–V32 Boolean findings and Foundation V1 thresholds are unchanged.

## New research question

Can one actual trainable native `MentraLM` Transformer learn five language-like questions in sequence while answering structurally new noun pairings without replaying earlier target-task labels? How much model capacity or isolation does complete retention require? Does earlier native learning make later skills cheaper to acquire?

### Data and generalization boundary

Eight noun tokens, four verb tokens, active/passive grammatical voice, negation and present/past tense. Every eight-token sentence describes an agent, a patient and an action with polarity/tense modifiers. Five explicit task queries ask for **agent, patient, action, polarity, tense**, in that order. An architectural *pointer* selects one of five candidate source-token positions; no unseen word generation is required. The answer is in the input by design. **All words and sentence patterns are represented in training**; what is held out is the **complete ordered agent/patient combination**. This does not establish transfer to novel words, grammar, conversation or meaning.

The seed-only pair split is deliberately frequency-balanced: 32/8/16 disjoint directed pairs for train/validation/test using shuffled cyclic offsets. Every noun occurs equally often as agent and patient within each split. Per skill sample 256 train, 96 validation, 128 heldout sentences, with 8/12/8 observations per directed pair respectively. Current-task training uses **240 AdamW steps ×32 examples** per skill (7,680 labeled presentations); each five-skill learner receives exactly **1,200 steps /38,400 current-task presentations per independent seed**. At no stage are earlier task labels fed into a later optimizer. Older heldout test answers are evaluated after each skill but are **not** part of the gradient, importance estimation or model selection in the fresh phase.

## Actual neural architectures and controls

All arms use the exact PyTorch `MentraLM` implementation committed to the repository (`mentra/model.py`, blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`), configured with a single 24-dimensional layer, two attention heads, and learned token/position embeddings (8,232 parameter native Transformer). These **native weights are updated directly** for skills 1–5 in the shared-updating arms. A task ID is explicitly provided; there is no inferred task router. Five distinct task-targets have separate token queries where stated.

| Control | Capacity/parameter mechanism | Earlier target labels replayed? |
|---|---|---|
| `routed_naive` | 8,952 shared trainable native Transformer+key parameters, plus 5 tiny private task queries; the shared native base keeps updating | No |
| `routed_ewc` | Exactly the same 8,952 model parameters, plus 17,664 float32 stored importance+anchor values; diagonal logit-Jacobian EWC on shared parameters, strength 10 chosen in development | No |
| `routed_frozen` | Same 8,952 parameters, but native encoder+key frozen after first skill; later only tiny query vectors train | No |
| `routed_independent` | Five completely separate 8,952-parameter native pointer models (44,760 parameter slots), each initialized identically and trained on one skill | No |
| `adapter_shared` | 8,232 shared trainable native Transformer and a 624-parameter key/query adapter per skill (11,352 model params total); earlier adapters excluded from later optimizers, native base continuously updates | No |
| `adapter_frozen` | Exact same 11,352-param architecture and labels, but native Transformer frozen after first skill, later train only new 624-param adapters | No |

The independent model retains skills by structural isolation and is NOT a lower-cost single shared-weight learner. The frozen-adapter result also uses structural isolation and adds trainable task-specific capacity as more skills arrive. The fixed 240-step training budget is the same across all six arms; model families have different parameter allocations and CPU costs.

## Development matrix: three native random seeds 56101–56103

Each arm has **3 seeds ×5 skills ×128 unseen-participant-pair sentences = 1,920 potential final answers**. All eighteen complete arm/seed records exist in the 83,090-byte local research evidence JSON, SHA256 `e6c1e2e71112b19cd6098556cdebba1350c1b96cbd01cdeb5144dce2f4bbca40`. The first attempt at running all 18 arms was interrupted after 14, so deterministic *development* arms were rerun and checkpointed; earlier completed outputs matched. This is **not extra independent replication**. Some older exploratory pilot sweeps on seed 56101 selected the 240-step budget and EWC strength, so these are NOT confirmatory results.

| Arm | Correct immediately after first learning all 5 skills | Final correct / 1,920 | Net forgotten | Model params | Extra memory floats |
|---|---:|---:|---:|---:|---:|
| `routed_naive` | 1,920 | 775 | **1,145** | 8,952 | 0 |
| `routed_ewc` | 1,920 | 768 | **1,152** | 8,952 | **17,664** |
| `routed_frozen` | 1,242 | 1,242 | 0 | 8,952 | 0 |
| `routed_independent` | 1,920 | **1,920** | 0 | **44,760** | 0 |
| `adapter_shared` | 1,920 | 869 | **1,051** | 11,352 | 0 |
| `adapter_frozen` | 1,920 | **1,920** | **0** | **11,352** | 0 |

`adapter_frozen` final by independent seed = **640,640,640 / 640**, while same-capacity `adapter_shared` = **349,256,264 / 640**, **all of which initially mastered 640/640**. Every old adapter's learned parameter hash stayed unchanged and the shared Transformer continued updating on every skill for `adapter_shared`. For `adapter_frozen`, old adapter hashes stayed unchanged **and the shared Transformer moved exactly zero** after skill 1. So the latter result is real **structural non-forgetting**, not proof that a single continuously plastic Transformer retains knowledge.

`routed_ewc` failed to improve on the unprotected model (768 versus 775 correct final). The cheaper `routed_frozen` model preserved what it acquired but could not reliably acquire later tasks with only a 24-parameter task query. A more expressive 624-parameter adapter can learn those tasks without modifying the original native representation.

## Forward-transfer and cost counterexample

The first time an arm achieved **two consecutive validation checks ≥90%**, evaluated every ten steps, is a measured mastery time; all arms **still ran 240 steps**, so this is *not* realized compute savings. Development aggregate required checkpoint steps for **skills 2–5**: frozen adapter **790** versus independent scratch models **290**. The frozen-adapter route was **2.72× slower to achieve those mastery checks**, so **there is no lower marginal training-cost transfer** under this protocol, despite its 100% retained final accuracy. No claims of faster acquisition should be inferred from perfect retention.

Local aggregate CPU process times (all three seeds, five skills/seed) were approximately 12.04 s frozen adapters, 14.12 s shared adapters, 13.22 s naive routed, 15.02 s routed EWC, 11.48 s frozen routed and 13.68 s independent routed (training only, not a normalized independent benchmark). The cached Python output source includes no original full GitHub CI results.

## Scoped verification, honesty and next gate

**15/15 local scoped V33 tests pass** covering balanced seed-only pair splits, active/passive semantics, distinct outputs, no duplicate samples or label leakage, true native Transformer updates, private adapter hash integrity, zero replay, and exact capacity accounting. Two test setup errors (attempting to ask for eight examples from a generator that enforces 32-pair balance) were corrected before the passing run; these were not model modifications or exclusions of a failed task.

Next: preregister **five completely untouched native training seeds 56201–56205**, all six arms, exact source Git blob locks, fixed 240 steps, no-retention-via-shared-weights claims, capacity accounting and forward-transfer gates. Confirm or reject the adapter-frozen retention claim independently, and measure the *cost* of isolation. Keep draft PR #26 unmerged; preserve Foundation thresholds and every V0.45–V32 adjudication.
