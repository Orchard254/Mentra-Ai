# Mentra V29–V30 — investigating plasticity gating and importance coverage (development)

**2026-11-10. Exploratory only.** The V28 confirmed five-skill neural learner scored 376/400 on fresh seeds but failed its strict no-forgetting gate (11 net lost, allowed at most 8). V29 and V30 are *new*, disjoint developmental experiments; earlier V28 fresh seeds 54401–54405 are NEVER used to tune or select between them.

## V29: end shared updates when current task is mastered — not promising

Three new development source seeds **54501–54503**, each native MentraLM source 64/64; four equal-capacity neural arms with 220 optimizer steps per task and current-task-only labels. Gate variants permanently set shared-torso optimizer LR to zero after two consecutive ten-step current training checks reach 40/40 or >=39/40, with at least 40 training steps before cutoff. The current task's readout continues training to the 220-step cap. Neither old labels nor old examples are replayed.

| Method | Immediately acquired /240 | Final /240 | Net forgotten |
|---|---:|---:|---:|
| Original online consolidation (shared torso always trainable) | **235** | **235** | 0 |
| Freeze shared after two perfect current-training checks | 233 | 234 | -1 |
| Freeze after two >=39/40 checks | 233 | 232 | 1 |
| Frozen torso after first skill | 203 | 203 | 0 |

The gate activated on **12/12 later skill stages** under both variants. Reduced shared updates did NOT outperform the EWC baseline on these three seeds; it sometimes reduced generalization for the newly learned skill. No prospective V29 superiority claim or fresh testing is justified from this exploratory signal. Local raw V29 JSON SHA-256 **`34b2c4602bb91cc2b537fde98a14995f87b11783fee5e1fb6318f3ce82994e30`** (74,141 UTF-8 bytes); source code is preserved in conversation artifact, not yet advertised as a GitHub file.

## V30: estimate old-skill importance from better current-skill inputs

A different approach preserves exactly the same EWC-inspired online importance/anchor memory of **2×1,024 =2,048 float32 values** and the exact routed neural architecture (**1,024 shared +5×66 readout weights =1,354**). It varies ONLY which current-task 40 training coordinates are selected to measure 16 or 80 output-logit Jacobian gradients when recording importance after learning each skill. The previous skill's examples and labels are never replayed later. Every arm gets identical 220 AdamW training steps per task, same data split, label budget, learning rate, source bank, parameter count, strength **120** and frozen prior readouts.

Five candidate strategies:
- **first8**: original V28 exactly, first 8 current training states.
- **uncertain8**: current model's lowest 8 logit margins (most ambiguous current training inputs, no teacher labels in selection).
- **confident8**: highest 8 margins.
- **diverse8**: greedy feature-space farthest-point coverage of 40 current states, seeded by first input, with no labels; still 8 states /16 gradient columns.
- **all40**: all 40 current training states /80 columns, about five times more importance-gradient work than first8 but same persistent 2,048 floats.

Five new development source seeds **54701–54705**, all 5 native pretrained sources 64/64 and frozen. The code's first8 arm was additionally compared to the exact original V28 — on V28 *development seed* 54301 only (not V28 fresh) — and reproduced every heldout stage score and shared-weight update norm, establishing baseline equivalence.

| V30 method | Immediately acquired /400 | Final heldout /400 | Net forgotten | CPU for importance measurements |
|---|---:|---:|---:|---:|
| Original first8 | 377 | 375 | 2 | 0.095 s |
| uncertain8 | 383 | 365 | **18** | 0.102 s |
| confident8 | 390 | 375 | 15 | 0.068 s |
| **diverse8** | **381** | **381** | **0** | 0.091 s |
| **all40** | 380 | **382** | **-2** | 0.412 s |

All methods had identical task-training label presentations: **5 seeds×5 skills×220 steps×16 examples=88,000 current-label presentations *per arm***. The full V30 study used five independent pretrained sources, and five correlated arms. Increasing importance sample coverage was mildly beneficial (+7 all40, +6 diverse8 vs first8) and avoiding high-margin-only or uncertain-only sampling matters. This was NOT a large or general breakthrough; one seed worsened with diverse8, and full40 must account for additional Jacobian compute.

Per seed first8 → all40 final scores: **54701 74→78; 54702 77→77; 54703 76→76; 54704 73→75; 54705 75→76**. Diverse8: [78,77,74,76,76]. These data and hyperparameter choices are exposed development; only completely new seeds can establish repeatability.

- **14/14 scoped new V30 tests pass**, including source freezing, no prior labels in later gradient updates, readout integrity, seed-only partitions, equal model/supervision sizes, and sampling only current-task train coordinates. Full original repository CI unrun.
- Full V30 development raw JSON: **187,255 bytes**, SHA256 **`88f14654e18be66d1ece9d1c8d27e0297e9bc431caae8e9b0c2d36e484bd7b45`**.
- Local machine: PyTorch 2.10.0+cpu; two CPU threads; timing is a local process measure, not matched independent hardware.

**Decision:** Prospectively lock unchanged V30 code/thresholds and reserved source seeds **54801–54805**; keep all five arms and negative cases; do not retune from fresh outcomes. A new importance-coverage result on these small tasks is still not real language understanding, autonomous new-operator discovery, or declining per-skill training cost.
