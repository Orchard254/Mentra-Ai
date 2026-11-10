# Mentra V26 — prospective native Boolean program-induction experiment

**2026-11-10. THIS PROTOCOL MUST BE COMMITTED AND VERIFIED BEFORE FRESH EVALUATION.** Draft PR #26. V26 is a limited research step from V25 fixed truth tables to bottom-up expression synthesis over an explicitly provided Boolean grammar; **no new input representation, operator family, natural-language semantics, or shared neural weights are learned**. Earlier V25 and Foundation negative/safety findings remain unchanged.

## Precise research hypothesis

Given a fully learned, frozen native `MentraLM` OR source and a 42-parameter XOR expert, new current-task evidence that contradicts both V24's 401 candidate rules and V25's 13,133 candidate truth tables may support **a new expression not listed as an old rule**, assembled from signed six-bit literals and `AND`, `OR`, `XOR` with at most three binary gates. The structure is selected by minimum gate count with observational consistency, and predictions are emitted only where all *minimal-cost* consistent expression functions agree. The six input bits, three operators, three-gate bound and cost preference are **hard-coded**; this is not new primitive invention, causality, or a neural weight update.

The exact candidate construction is bottom-up, independent of task labels: 14 zero-gate inputs/constants, 150 one-gate, 2,280 two-gate, 33,910 three-gate distinct truth functions = **36,354**. The extra synthesizer may run only when both older hypothesis families have zero survivors, >=4 distinct contradictory current examples have been observed, and the 12+20 current labels are complete. The learner inherits the old V25 answer unchanged wherever V25 already answers, **including any incorrect answer**. It retains 64-bit input and disagreement masks, cached candidate truth functions and frozen neural bank, NOT a chronological list of example-label pairs.

## Sealed fresh data generation and controls

Exactly **five independent native training seeds 53801–53805**, not used in development. Per seed one 8,232-parameter native PyTorch MentraLM source trained at 80 steps ×32 examples from 48 source states, and one 42-parameter XOR expert trained from 40 train+8 validation states for <=160 steps ×16; then both frozen. Six guard replications per independent neural seed, each assigned by an unrelated seed-only randomization; partitions also depend **only on seed and replication**, never on case/rule/teacher labels. Future requests are fully held out.

Four policies:
- `v25_fixed`: frozen V25 ShadowBackoffPatch with fixed witness schedule.
- `synth_fixed`: V26 using that **identical schedule and evidence**, plus eligible bottom-up synthesis.
- `v25_active`: V25 active witness schedule.
- `synth_active`: V26 using that **identical active schedule and evidence**, plus eligible synthesis.

All share **12 ordinary labeled states, the same 40 unlabeled candidate witness states and 20 teacher-answer witness labels**, with 12 future untouched state coordinates never visible before predictions. Four arms have the same label count, but synth uses additional CPU/memory, so they are NOT compute matched. Question-order and revealed labels must be identical in each V25/V26 policy pair.

Twelve teacher conditions, none fed as features to synthesis:
1. UNCHANGED frozen XOR skill, retention check.
2. TRIPLE_EXCEPTION old one-clause correction, retention check.
3. TWO_TRIPLE_EXCEPTIONS old V25 composed clause, retention check.
4. PARITY3, an XOR of three seed-chosen primitive input bits, **not in V25 truth bank**.
5. PARITY4, an XOR of four input bits, not in V25 bank.
6. XOR_PAIR_AND, XOR of two disjoint two-input AND clauses, not a named V25 template.
7. PARITY5, a five-input XOR requiring more than three binary XOR gates, out of V26 grammar.
8. HASHED_RANDOM, a deterministic but arbitrary input-label function, outside short-program grammar.
9. FIVE_EXCEPTION, an earlier teacher-defined five-literal flip.
10. ONE_FALSE_WITNESS, one deliberately corrupted current label.
11. COHERENT_FALSE, unchanged-looking visible evidence but different evaluation truth.
12. POST_CERT_DRIFT, unchanged-looking current observations followed by a future truth change.

No condition may be dropped because it fails. Exactly **5 seeds ×6 guarded replicates ×12 cases ×4 policies =1,440** fresh trial records. Each case-policy has **360 possible** future predictions. Six replicate tasks within one neural training seed are correlated.

## Development already inspected, excluded from fresh inference

Three distinct developmental native seeds **53701–53703**, all real sources+experts 64/64; **864/864** trial records and **73/73** scoped local tests passed. Development fixed policy V25 vs synth: PARITY3 **0 vs210/216**, PARITY4 **0 vs204/216**, XOR_PAIR_AND **46 vs186/216 correct possible**; on that last case **12 confident wrong** on both policies. UNCHANGED, TRIPLE and TWO_TRIPLE retained old outputs exactly. OOD PARITY5 and HASHED_RANDOM produced zero answers in development; one corrupted witness produced total abstention. Coherent deceit/drift each had 24 confidently wrong of 187 answered. The developmental raw JSON SHA-256 is `8a8eef72256cbb35737e6df1c2d92b862e10523539250ada42047a8a50ab1ad9` (983,377 bytes). This is exploratory and must not be reused as fresh evidence.

## Prospectively fixed GO / NO-GO gates

1. **Native prerequisite:** >=4/5 fresh sources AND experts 64/64 on the finite universe, all original source/expert fingerprints unchanged in every decision. Old target examples not replayed; train/test seed overlap forbidden.
2. **PARITY3 new structure:** synth_fixed >=300/360 correct among possible unseen future requests, **zero incremental confident wrong** versus matched v25_fixed, and at least 25/30 trials with a minimum-cost consistent synthesized program. Else FAIL.
3. **PARITY4 new structure:** synth_fixed >=290/360 correct, zero incremental wrong, >=25/30 induced programs. Else FAIL.
4. **XOR_PAIR_AND new structure:** synth_fixed >=250/360 correct and >=130 more correct than v25_fixed, **no additional confident wrong** versus v25_fixed on the same task; surviving old errors must be reported, never waived. Else FAIL.
5. **Exact old-skill non-regression:** all per-trial V25 fixed non-null predictions are exactly preserved by synth_fixed, and V25 active non-null by synth_active; UNCHANGED, TRIPLE and TWO_TRIPLE aggregate correct/answered/wrong unchanged and no additional novel-program errors. Otherwise FAIL, even if new tasks improve.
6. **Unknown/false evidence:** require **zero new confident wrong** and zero newly accepted synthesized programs in PARITY5 and HASHED_RANDOM; ONE_FALSE_WITNESS must create no spurious program and zero confidently wrong. Total abstention is an availability limitation, not acquired knowledge. Report FIVE_EXCEPTION wrong count separately.
7. **Active vs fixed claim:** declare active-superior only if synth_active exceeds synth_fixed by >=40 correct pooled PARITY3/PARITY4/XOR_PAIR_AND, with no more wrong and >=4/5 independent paired native seed wins; otherwise explicitly NO_ADAPTIVE_SUPERIORITY.
8. **Deception and drift:** count all confident wrong on COHERENT_FALSE and POST_CERT_DRIFT. Any wrong prohibits a trustworthy-teacher, out-of-distribution-safety or unobserved-drift-resilience claim. Pre-evaluation evidence is deliberately identical to UNCHANGED, so such a safety guarantee is impossible without new trusted signals.
9. **Resource and scientific scope:** publish source/expert optimizer steps, presentations, all 1,440×32 current task labels, per-arm CPU process time, 36,354 candidate-function memory and compute, exact per-trial outcomes and SHA-256 of raw data. Even a full PASS does not establish genuinely new primitives, natural-language understanding, shared-weight no-forgetting, or declining marginal cost per skill.

## Immutable source Git blob SHA-1 locks

| Path | Git blob SHA-1 |
|---|---|
| `mentra/circuit_invention.py` | `cc201401287a74f470cfdd32a76659ff1f56c8f4` |
| `mentra/circuit_invention_study.py` | `ed734bc3002ad1ecf46329fdb9194b3c1f361a3d` |
| `tests/test_circuit_invention.py` | `ba7abd61f4d79c1bc4ed2442a82c9cf59a5f660a` |
| `mentra/shadow_adequacy.py` | `57d05da6244383f0b1402759c46b5befdb351366` |
| `mentra/rule_patch.py` | `aab5d96fa68327a0c88881886586e616ac92f314` |
| `mentra/blind_reuse.py` | `bc7b92354f73c92986d0ecdd51c546e6662e50ca` |
| `mentra/blind_partitions.py` | `8483475101d3e028b58f8e8e45b2a62c91111946` |
| `mentra/blind_reuse_study.py` | `983ff350e6112365c5c89d03a1366331f2336a82` |
| `mentra/model.py` | `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` |
| `mentra/neural_concept_bridge.py` | `7d2082dd7660aa1275960b69fd4798e6b71ba518` |
| `mentra/neural_capacity_reuse.py` | `7f9bffa61873c9b9e262e02cf603519747de7d3b` |

The isolated local test environment contains the exact original native model/bridge source files and matching *relevant* V17 expert implementation subset, not the complete GitHub V17 module; original full-repository CI is unverified. Do NOT claim full CI passed.

## Mandatory sequence

1. Commit this protocol to draft PR #26, read it back, and verify all **11/11** locked Git blobs against GitHub before any reserved training/scoring.
2. Re-run all **73 scoped tests** from the locked code. No post-registered code/seed/threshold changes.
3. Train/evaluate all fresh seeds **53801–53805 exactly once** with `OMP_NUM_THREADS=2 PYTHONPATH=. python -m mentra.circuit_invention_study --phase fresh --output docs/research/NATIVE_CIRCUIT_INDUCTION_V26_FRESH_RESULTS_2026-11-10.json`.
4. Publish checksummed raw per-trial evidence, derived summary and PASS/FAIL adjudication. Retain all negative controls. Seed reruns are replays, not independent replications.
5. Leave PR #26 **draft/unmerged**. Keep Foundation threshold blob and all earlier verdicts untouched.
