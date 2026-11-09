# Mentra Joint Fault Diagnosis V1 — prospective CPU study

**Date:** 2026-11-09. Research-only addition to draft PR #26. **Commit this preregistration and the exact code/test source BEFORE running seeds 13601–13605.** Development seeds 13501–13503 were already examined; their outcomes are not confirmation. This is a synthetic feasibility study, not proof of physical or semantic understanding.

## Question
Can an experience-driven knowledge controller tell apart a change in sensor representation, an actual change in a learned target relationship, and occasional incorrect teacher feedback, while retaining genuinely unaffected knowledge? Can it **fail closed** if calibration, action identity, or trusted audit evidence is inadequate?

## Locked experimental design

Eight previously learned binary intervention properties. One immutable base concept (parity of properties 0,1,2), immutable old target (XOR of base and property 3), sibling (XOR of base and property 4), and old descendant (XOR of old target and property 5). Old source / target / sibling / descendant setup costs 80+64+64+64 = **272 supervised label presentations per condition and seed**. Their previous training state is generated anew for each independent trial; new-world repair uses **no old training-example replay**.

Each environment has **26 sensor channels** (3 independently noisy, randomly located and polarized channels per underlying action plus two distractors), with **8% per-channel flips**. Sensor alignment is learned from 32 before/after pairs for each of eight **stable, correctly named intervention IDs**. A reference world uses its own 256 paired calibrations. A new site independently either retains or rewires all sensor positions, still using 256 fresh calibration pairs. Each later object/state observation averages five independently generated sensor readings. A new site never receives a latent-vector label or true target formula. Stable intervention identities are an important **engineered assumption**, not a learned physical fact.

Original source concepts, query pool, and audit pool are disjoint in the 256-state world. Anchors: eight fixed states. For each anchor, obtain nine independently perturbed Boolean teacher answers for **each of two frozen source concepts**, for 8×2×9=144 teacher response bits. An accepted answer needs at least **6 of 9 agreeing votes**; a 5:4 or 4:5 split fails closed. In ordinary trials teacher flips are deterministic pseudorandom with p=0.06 per response (p=0.09 for NOISE_ONLY and p=0 for CLEAN), seeded by seed, condition, state, question type and repetition. These probabilities are a teacher-model assumption, not measured real-world reliability.

Only after parent/sibling anchors pass may the controller search the **predefined finite 2-input Boolean grammar**: two frozen sources × eight raw action properties × 16 possible truth tables, with output-equivalent hypotheses merged. It requests at most 24 adaptively chosen target states (each costs 9 teacher responses). Once every hypothesis agrees throughout the *full* 256-state domain, it requires at least four target questions plus **two independent 9-response audit questions** from a distinct teacher channel. The independent channel is simulated as statistically separately sampled and **unpoisoned** in adversarial teacher controls. Any contradictory audit, unknown source, ambiguous sensor mapping, inconsistent requested action, or ambiguous vote **blocks the old target and descendants**. The safe registry preserves parent/sibling knowledge; old targets and descendants cannot silently return after revision.

### Fixed five ordinary conditions (all for each fresh seed)
- `CLEAN`: original sensor mapping, unchanged target rule, no label flips. Expected: old concept revalidated, no false revision.
- `SENSOR_ONLY`: new sensor positions/polarities, unchanged target, p=0.06 teacher flips. Expected: detect sensor rewiring and retain target rule.
- `RULE_ONLY`: old sensor positions, new rule `parent OR property3`, p=0.06 teacher flips. Expected: detect/revise target only.
- `BOTH`: new sensors and new OR target rule, p=0.06 flips. Expected: repair both without touching parent/sibling.
- `NOISE_ONLY`: old sensors and unchanged XOR rule, p=0.09 flips. Expected: repeated observations treat sporadic wrong teacher answers as noise, **not** concept drift.

**Fresh seeds:** 13601, 13602, 13603, 13604, 13605. **Study order:** SENSOR_ONLY, RULE_ONLY, BOTH, NOISE_ONLY, CLEAN. Each trial draws new deterministic SHA-ranked partition of 256 latent configurations: 8 anchor, 80 source-training, 64 other prior-training, 48 eligible target questions, 2 independent audit, 54 held-out. Evaluation labels are never read by the learner, query selector, or stop decision. All outcomes and failures preserved.

### Mandatory failure controls (execute on all five fresh seeds, after main study)
1. **Scrambled action names** during calibration (`BOTH`): must abstain on all 54, not infer a changed concept from incorrect sensor identities.
2. **Only 8 transitions per action** instead of 32 (`RULE_ONLY`): cannot calibrate, must abstain without new teacher labels.
3. **Correlated dishonest training teacher** (all nine labels inverted for target queries) but **independent true-audit teacher** (`BOTH`): must refuse a false repair and abstain.
4. **Same dishonest source for both training and audit** (`BOTH`, explicit negative control): possible false certification is expected and must be reported candidly. Majority voting cannot solve systemic lying without independent evidence; any apparent success here MUST NOT be counted as general robustness.

## Predeclared primary gate
All **25 normal trials** must (a) complete without exception, (b) score 54/54 on target held-out labels with full coverage, (c) preserve parent/sibling on their 54 held-out rows, (d) leave old source/target/descendant snapshots byte-identical, (e) never expose a prior dependent child after revision, (f) correctly separate sensor-rewire from changed-rule conditions and avoid false revisions on CLEAN/NOISE_ONLY, and (g) use zero held-out labels for training. Every negative control must be recorded and the first three must abstain on each seed. Any failure -> **NOT PASSED**. The fourth negative control documents a fundamental unidentifiability without independently trustworthy testimony; no pass threshold is given for an incorrect model.

Costs must report: 272 past supervised labels *per condition*, new 9-response question count, reference/new calibration transitions, 5-frame observation cost, actual activated actions per probe, target query counts, audit counts, source/target accuracy and coverage separately (abstention is not an incorrect prediction). Report distribution of label-vote disagreements. Control costs are separate; never combine accuracy with coverage.

## Integrity and hard limits
- `mentra/joint_fault_diagnosis.py` SHA-256: `24594b95b58bce2e2843b9db99a61fe3b7c92e97d56aedb4b273741a11fc24d9`
- `mentra/joint_fault_study.py` SHA-256: `752e9be8064eb8ca25b7aba2f073ed8cca0df1711fc34aed77eaf634771f3013`
- `tests/test_joint_fault_diagnosis.py` SHA-256: `7e9070e1c440800a6ca9a80149e058b0f8da3c24a938a3718d45c74ad8cb858e`
- `scripts/run_joint_fault_cpu.sh` SHA-256: `6317bb8bd6f83c612a4b839dfc54855f9b3fbb9d4617410416013874a39569d0`
- Unit preflight: 15/15 targeted tests passing, Python 3.13.5, standard library. Existing original repository's `mentra/__init__.py` imports Torch; full repository integration has **not** been run in this lightweight local workspace.
- Foundation V1 threshold blob remains Git SHA-1 `9e29c876ec584a629da3aa2fc056b532be0d47bf`. No neural training, original gate mutation, GitHub Actions runs, or PR merge. PR #26 stays draft.

**Limitations:** Teacher formulas and latent laws are known only to a separate evaluator, but the learner is engineered around stable action IDs, exact finite Boolean features, uniform i.i.d. label-noise assumption, 2-input grammar and separate honest audit. Neither open-world root-cause inference nor arbitrary language/visual understanding is demonstrated. Fresh seeds are public, not cryptographically sealed.
