# Mentra V35 — low-label neural adapter equivalence, exploratory development

**2026-11-10. Development only, NOT independent confirmation.** This follows V34's prospective 352-current-label supervised neural skill reuse and tests whether current-task verification can use 16 or 32 selected answers without changing the previous frozen base, task order or 240-step new-adapter training budget.

## What is, and is not, learned

V35's teacher-facing router observes an existing task's **unlabeled** 256 training +96 validation sentence inputs and the frozen adapters' predicted answer positions. It may request at most 12 train +4 validation labels (16), or 24 train +8 validation (32), drawn by either seeded random selection or cost-stratified candidate-disagreement plus grammatical-form coverage. It never requests a future held-out answer or a previous task's labeled examples. A route is accepted only if all **actually queried** current labels agree with its prediction on both disjoint splits. If no candidate survives, V35 trains a new adapter on all **256+96** current training/validation labels; these include any already requested labels, without double counting. The base MentraLM Transformer is trained only on the first skill, then frozen; previously learned 624-parameter adapters are also frozen. Task meaning and known alias mapping are present in **teacher/evaluation code only**; the router cannot see them.

The original 11 synthetically generated grammar tasks remain: AGENT, PATIENT, ACTION, POLARITY, TENSE, AGENT_ALIAS, FIRST_NOUN, ACTION_ALIAS, SECOND_NOUN, TENSE_ALIAS, PATIENT_ALIAS. Of the 11, seven underlying functions are distinct and four are deliberately repeated. This is **supervised behavioral equivalence checking**, not interpretation of instructions, automatic feature invention, continually updated shared-neural retention, or robust unrestricted language understanding.

The **reference 352-label arm** is an exact V34-style 96%-of-each-split route verification on these new seed-based partitions. The **always-new arm** trains 11 adapters. Four smaller-label arms: `random32`, `disagreement32`, `random16`, and `disagreement16`. Disagreement asks questions where *currently viable* old adapters predict different output positions, while also favoring grammatical-form diversity. When there is only one candidate, that part of the disagreement score is zero; diversity is then just a hand-engineered acquisition heuristic.

## Development seeds 56501–56503, audited

Each seed has independently initialized native MentraLM weights and 11 tasks, trained using exactly V34's fixed 240 AdamW steps ×32 current-task training examples for a *new* route. Previously learned labels are never replayed. Three independently seeded models ×six study arms ×11 skills = 198 stage observations. The complete **448,622-byte** development raw JSON has SHA-256 `cfbb505669283593758f89122a38c7dd405329e642e21beeda9cb7959ab153f3`, and is a local evidence artifact, not claimed as a GitHub blob. A combined 44-test suite exceeded the environment timeout before producing a verdict; the **14 new V35 tests independently completed and passed**. The earlier V33/V34 suites passed in their own prior rounds, but a full simultaneous 44/44 result is **not** claimed here.

| Arm | Heldout correct /4,224 | Reused /12 opportunities | Unique current labels (all 33 stages) | New adapter optimizer steps | Below-96%-full-check accepted routes | False reuse on rare new-rule diagnostic |
|---|---:|---:|---:|---:|---:|---:|
| Full 352 | 4,169 | 10 | 11,616 | 5,520 | 0 | 0 |
| Random 32 | 4,169 | 10 | **8,416** | 5,520 | 0 | 0 |
| Disagreement 32 | 4,169 | 10 | **8,416** | 5,520 | 0 | 0 |
| Random 16 | 4,206 | 11 | 7,920 | 5,280 | **1** | 0 |
| Disagreement 16 | 4,206 | 11 | 7,920 | 5,280 | **1** | **1** |
| Always new | 4,169 | 0 | 11,616 | 7,920 | — | — |

The 32-label approaches reduce current-label requests by **3,200/11,616=27.55%** while matching the full-check output and allocations in all three development seeds; **they do NOT beat equal-budget random sampling** on this small curriculum. Their active route-selection compute may be different, and this table excludes separate diagnostic/evaluation labels.

The 16-label arms appear more accurate only because they accepted PATIENT_ALIAS from an **undertrained** old adapter on development seed 56501. That adapter scored **243/256 training**, **87/96 validation** against the actual teacher—a direct violation of V34's 96% full-data criterion (requires 246/256 and 93/96). Such reuse is counted as correct *nominal task meaning*, but **subthreshold functional reuse** and thus a safety concern. It also changes later trained-route initializations and comparative heldout scores; higher pooled accuracy does not erase the gate failure.

An additional teacher-blind **rare grammatical exception** task is AGENT except for voice=passive, verb in {2,3}, negated, past, when it asks FIRST_NOUN instead. The teacher's exception predicate is never supplied to the router; verification answers are available only on requested inputs. The full352 and 32-label arms rejected this new function in all three development seeds. `disagreement16` **falsely accepted it in seed 56503**, even though its nominal 11-skill curriculum showed no wrong route identity. This confirms a lower-budget generalization hazard. The diagnostic consumes **additional, separately counted** teacher labels and is never optimized against heldout truth. A separate adversarial-post-query proof also constructs an unqueried differing state, showing that no finite sampled verification can certify equivalence on unseen future shifts.

Three-seed development data were used to **select the 32-label target and the exact gates** below. No later run on these seeds qualifies as independent prospective confirmation. The new implementation Git blob is `9a757fe9bc627b14b1ad48025459fa6e0baa25a3`, tests Git blob `5cfc299dde9947d0cb5d452bb1efc6de3d9a3abc`, with the V34 native model and training source unchanged.

**Next:** commit exact source/tests plus a strict five-fresh-seed preregistration before any reserved seed 56601–56605 is touched; report quality and sparse near-match safety before declaring label-efficiency a success.
