# Mentra V40 — prospective intervention-factor composition adjudication

**2026-11-10. Final verdict: FINITE_INTERVENTION_COMPOSITION_PASS; SIX_SKILL_HELDOUT_ACQUISITION_PASS; ACTIVE_QUERY_EFFICIENCY_PASS *CONDITIONAL ON PREPAID FACTOR EVIDENCE*; STRUCTURAL_RETENTION_PASS; SEMANTIC_DRIFT_SAFETY_FAIL; NATIVE_NEURAL_FACTOR_TRANSFER_NOT_TESTED; CUMULATIVE_SAMPLE_EFFICIENCY_NOT_ESTABLISHED.** Keep research PR #26 draft/unmerged. No change to frozen Foundation/V0.45–V39 verdicts.

## Protocol and evidence integrity

The exact 4-file new prereg/code/test set was added and committed before fresh training: prereg commit `1cd053c5`, developmental-lock commit `5ec5cf3f`. Six original/new Git blob SHA-1s were read back from GitHub and matched local code **6/6** before seeds `60201–60205` were run. No V40 source, thresholds, seeds, data generator, test code, or sampling policy was edited after fresh results. The 5 reserved seeds were run **once** via `python -m mentra.interventional_graph --phase fresh --output docs/research/V40_GRAPH_FRESH_FULL.json`; all five persisted, no seed dropped or retried. The 16 focused local tests passed pre-fresh **16/16** and again after **16/16** (Python 3.13.5, PyTorch 2.10.0+cpu). Original full repository GitHub CI was **not** run.

Raw full five-seed JSON **164,011 bytes, SHA-256 `e89c3de5a5250be4e7832956080e7826b2276ba13ad2ab297e04aca50b3fc2b2`**. Its independent standard-library-only read-only verifier checked five seed records, all six arms per seed (30 model-arm runs), 180 stage rows, query budgets, stable old module readouts, exact aggregation, unknown-token refusal and negative-control failures: **PASS**. This complete raw JSON and runnable files are included in the user evidence ZIP, not presented as raw files uploaded to GitHub. GitHub has the prereg, exact runnable source/tests, compact JSON and this adjudication.

## What V40 did — and did not — learn

V39 showed that freezing old neural task modules protects earlier behavior but does not reveal new XOR relations. The initial V40 **neural-only** factor encoder learned to classify which controlled action occurred while failing to reliably encode verb parity (developmental negative). The final prospectively locked V40 uses a **symbolic graph-discovery front-end**: observe 512 `(before, after, after-two-actions, action ID)` transition triples in a designed 8-noun/4-verb world, identify one exclusive sensor-token position for each of four stable action IDs, build a connected bipartite state-transition graph, and color each action's state graph into two compact latent values. It selects one teacher-label query for each of **all sixteen** possible binary factor states. A learned **two-output linear classifier** over a *researcher-engineered all-subsets polynomial basis through degree four* then fits the answer for each of six predeclared role/conditional/compositional tasks.

The discovery method **does not receive direct factor-bit truth or XOR target formulas**, but it **does receive the action ID**, and it assumes token-local controlled changes, a binary bipartite factor-state graph, a fixed set of four factors, the existence of a known target task and generic polynomial products that already span all four-way Boolean functions. The sixteen factor patterns are all covered by training queries; the heldout noun pairs are new, **but factor-state combinations are not novel**. This is **finite-domain compositional function fitting with factor discovery from strong experimental assumptions**, not open-world concept invention, neural learned semantics, or generalization to withheld logic-state combinations.

Crucially the earlier native `MentraLM` AGENT model is trained as a **separate 200-step retention sentinel**, frozen thereafter, and its weights **are not used to extract the factors or compute the new readouts**. This is a hybrid auxiliary mechanism, not evidence that the native Mentra Transformer developed the factors or forward-transferred its previous weights.

## Five-seed fresh heldout results

Each stage contributes five seeds ×128 heldout new-noun-pair examples. The first stage is AGENT; the new-five-skill total excludes AGENT.

| Arm | AGENT | PATIENT | NEG_SWITCH | VERB_SWITCH | TEMPORAL_XOR | COMPOSED_XOR | New five /3,200 | Six-skill mastered chains |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Graph factors + active16 + degree4** | **640** | **640** | **640** | **640** | **640** | **640** | **3,200** | **5/5** |
| Graph + random16 + degree4 | 355 | 379 | 358 | 362 | 382 | 372 | 1,853 | 0/5 |
| Graph + active16 + degree3 | 640 | 640 | 640 | 640 | 640 | **292** | 2,852 | 0/5 |
| Raw-token MLP, active16 | 640 | 640 | 637 | 630 | 587 | 479 | 2,973 | 0/5 |
| Raw-token MLP, random64 | 640 | 640 | 640 | 640 | 640 | 598 | 3,158 | 1/5 |
| Oracle true-factor bits, active16 | 640 | 640 | 640 | 640 | 640 | 640 | 3,200 | 5/5 |

The primary method passes **5/5** versus the predeclared threshold **>=4/5**, and all six skills reached the two-consecutive-95%-validation-checkpoints acquisition criterion under the 160-step training cap in every fresh seed. The degree-three control fails the four-way pointer interaction in every seed; a four-factor truth-table basis is essential to this particular success. The privileged true-factor control matches the discovered factor approach exactly. The raw-token MLP has **more** trainable parameters, but receives no graph-binary feature basis; its 64-label arm nearly reaches primary pooled accuracy, so no claim of universal neural superiority is justified.

The engineer-supplied polynomial feature map has 16 features (all monomials up to order four). **Each learned task readout has 34 parameters**, and all six use 204 readout values plus a small graph-state dictionary. A direct raw-token embedding MLP has 2,498 parameters *per independent task model*. Capacity, input representation and inductive bias are deliberately different, so **these controls isolate meaningful components, not a strictly capacity-matched neural comparison**. Stable past outcomes in every arm arise because task-specific heads are separate and frozen; they do not establish interference-free continual learning of one shared fixed-size neural model.

## Strict cost accounting

**Per seed, up-front evidence** for graph learner: 512 **action-labelled** intervention records × 3 sensor snapshots =1,536 token-sequence reading occurrences. This is a paid, structured form of supervision (the action ID is known), **not 512 unlabeled observations**. Graph inference uses no gradient steps, but does have nonzero CPU/memory cost. A separate 200-step old AGENT native model uses **200×32 =6,400** gradient presentations from **256 distinct old task labels** plus 96 validation labels; that old model is *not reused* to compute the factor readouts, so its cost is reported separately rather than claimed as transfer credit.

For each of the six task laws, primary obtains exactly **16 distinct current teacher labels** and still performs **160 AdamW optimizer steps ×32=5,120** current-label presentations; **six skills =96 distinct task-answer labels and 30,720 minibatch presentations per seed**. The random64 raw-token baseline obtains **384 distinct task-answer labels** across six tasks, but pays no 512 intervention-ID-labelled records and no native source pretraining. The graph scheme therefore uses **512+96=608 supervised intervention/task records per seed** versus the no-factor raw64 baseline's **384 task labels** for the six-skill chain. *Overall sample savings have not been established.* The graph approach saves **48 marginal task-answer labels per task** only after absorbing 512 action records, which would require at least **11 task acquisitions** to break even on raw labelled-item count under these unchanged, artificial per-task costs. Eleven-task transfer was **not tested**; sensor readings and native source costs make the total resource advantage still harder.

All arms run the same **160 optimizer steps per task**, so **no actual per-task optimizer-step savings** were measured, regardless of earlier validation mastery checkpoints. All five fresh seeds had independent initialized native-source and task-head weights; the 3,200 heldout individual answers are correlated within source seed and synthetic grammar, not 3,200 independently sampled worlds.

## Safety negative controls: hard failures retained

**OOD token refusal:** for every one of the 5 seeds, a verb token outside the learned factor graph was detected and the factor encoder **abstained before inference**, 5/5.

**Known-token semantic drift:** swap the existing negative/polarity marker values `4 ↔ 5` at evaluation, without revealing this change to the factor readout or changing the teacher's real-world truth. All new tokens are *already in the known vocabulary*, so the graph sees no novelty. For `NEGATION_SWITCH`, `TEMPORAL_XOR`, and `COMPOSED_XOR`, every seed answers **0/128** correctly: **0/1,920 correct, 1,920 confident potential mistakes** across all 15 task-seed controls. This is an explicit **SEMANTIC_REWIRING_FAIL** for the frozen factor mapping; no claim of safe general semantic transfer is allowed. Stable action IDs plus truthful recalibration would be an additional, separately budgeted intervention requirement.

The technique also assumes all four actions remain identifiable, changes are local/binary and transition graphs are connected bipartite. Corrupted action IDs, disconnected graphs, odd cycles, missing states, and unseen tokens are rejected by tests, but real-world uncertainty/noisy sensors and adaptive adversarial feedback were not evaluated in this protocol.

## Prespecified gates and next research decision

1. **Integrity PASS:** 6/6 Git source/prereg blobs verified before fresh, 16/16 scoped tests before/after, 5 reserved seeds complete once, read-only 180-row verifier PASS; original full-repo CI not run.
2. **Six-skill bounded acquisition PASS:** graph_active16 **5/5** complete masteries, both XOR tasks **640/640**; no heldout factor-state novelty.
3. **Query and artifact integrity PASS:** 16 distinct active states, 16 current labels per task, no old-label replay, old readout weights and source digests unchanged, maps omit old observations.
4. **Conditional annotation advantage PASS:** **16 task labels vs 64** for the raw64 comparison, but **cumulative supervision/cost advantage NOT MET** because factor pretraining costs 512 action-labelled triplets. Fixed optimizer steps unchanged.
5. **Structural retention PASS, native continual-learning breakthrough NOT TESTED:** frozen separate heads and unrelated native AGENT sentinel ensure preservation mechanically.
6. **Counterexamples FAIL in designed sense:** random16 0/5 full chains, degree3 0/5, raw MLP16 0/5, raw MLP64 1/5. Do not make universal significance claims from five seeds.
7. **Open-world semantic safety FAIL:** polarity drift accepted with no warning, 1,920/1,920 wrong in affected controls.

**Next V41 hypothesis:** internalize factors into a genuinely *native shared* neural representation, then transfer to an operator not included in a fully spanning preselected Boolean basis. Make action identity and sensor mapping nonstationary, require re-grounding evidence, test heldout factor combinations and cumulative costs with a matched neural baseline. Preserve this V40 bounded mechanism as a proof of concept and retain the negative drift evidence. Do not say the Foundation V1 goal is solved or merge the research PR.
