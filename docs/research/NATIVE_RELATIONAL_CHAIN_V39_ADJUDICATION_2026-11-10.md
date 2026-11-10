# Mentra V39 — six-skill native relational-chain adjudication

**2026-11-10. Verdict: SOURCE_ROLE_MASTERY_PASS; REPLAY_FREE_FROZEN_RETENTION_PASS; SIX_SKILL_COMPOSITION_MASTERY_FAIL; SHARED_PLASTICITY_RETENTION_FAIL; MARGINAL_COST_ADVANTAGE_NOT_DEMONSTRATED.** Research PR #26 stays **draft/unmerged**, and prior Foundation/V0.45–V38 decisions remain intact.

## What was tested

This experiment deliberately moves beyond V38's lexical re-expression of the same AGENT rule to **six different externally supplied task laws** and three symbolic rule families, using the *exact original native* `MentraLM` hidden Transformer and small pointer decision heads. A teacher supplies actor/patient, negation, tense and verb tokens in a researcher-designed eight-noun/four-verb miniature language; model output is a pointer to one of two noun positions within five allowed positions. The task ID is supplied by the chosen route and masked out of native input; no natural-language instruction, user semantics, environment interaction, discovered factor symbols or unsupervised concept discovery is demonstrated.

Tasks in order: AGENT; PATIENT; NEGATION_SWITCH; VERB_SWITCH; TEMPORAL_XOR (negation XOR tense); COMPOSED_XOR (verb parity XOR negation XOR tense). Last two require combining more than one field; an exhaustive unit test verifies no single verb/voice/negation/tense feature fixes their answer. Each skill receives 256 unique training examples, 96 validation examples and 128 heldout complete-new-noun-pair examples. The heldout noun-pair partitions are disjoint inside each seed, though many surface tokens and grammar forms recur, by design.

Three arms use the ordinary 624-parameter pointer head per new skill: `frozen_routes`, `plastic_no_replay`, and `scratch_independent`. Two additional arms use an explicit **3,362-parameter nonlinear composer per new skill**, a larger two-output MLP of four selected native hidden positions: `frozen_composer` and capacity-matched `scratch_composer`. The learner does not receive the teacher's Boolean rules or direct feature-bit labels. The four positions are preselected by researchers, however, and this is an important inductive-bias advantage that must not be confused with autonomous factor discovery.

## Integrity evidence

The experiment protocol and the development results were committed at `8b7e13f9` **before any reserved fresh scoring**. The exact four added source/test blob SHA-1s and original `mentra/model.py` blob `ccd3fa1e...` were separately fetched and verified **all 5/5 matching locally tested bytes before fresh**. 17/17 focused local CPU tests passed, and again **17/17 passed after fresh**, Python 3.13.5 / PyTorch 2.10.0+cpu. Full original repository CI has **not** been run.

All five distinct reserved seeds `59301–59305` completed with **15/15 linear/plastic/scratch arms plus 10/10 nonlinear arms = 25/25 arm runs**, 6 task records per linear run (90 total) and 5 post-source task records per nonlinear run (50 total). There were no replacements or fresh-seed retries. Raw JSON complete local evidence:

- Linear study raw SHA-256: `0bde4a73398b0dfea7315202177bcaa92e3a77142e8e02e06d0b135a8d8ff1e5`.
- Nonlinear study raw SHA-256: `2a98b7823d0e937dc68ed7f93efb107d684bed95b8647abd34e861003df1ba17`.
- Both were independently re-read by `verify_v39_evidence.py` after fresh: five distinct seeds each, 25 model-arm groups, exact task sequences, 200 steps×32 presentations each training phase, per-stage scores and summary consistency, frozen source/old route checks, and no old-label replay flags.
- These raw files and source/test logs are in the user evidence ZIP, not falsely described as uploaded raw files to the GitHub branch. The GitHub branch contains the full runnable learner/test source, prereg, compact fresh summary and adjudication.

The harness calculates per-task teacher targets from predeclared formulas, but optimizers receive **only current-task labeled training examples**; complete prior task examples appear only in read-only retention evaluation. The targeted tests and invariance digests are evidence about this scoped implementation, not formal proof against all possible data leakage.

## Five-seed fresh heldout results

Each task column is correct predictions out of **640**, i.e. five seeds ×128 heldout inputs. Chance for a balanced two-pointer decision is approximately 320/640. New-skill aggregate excludes the initial AGENT stage.

| Arm | AGENT | PATIENT | NEGATION_SWITCH | VERB_SWITCH | TEMPORAL_XOR | COMPOSED_XOR | New five tasks /3,200 | Previously correct lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen linear routes | **640** | **640** | 313 | 309 | 336 | 356 | **1,954** | **0** |
| Plastic shared native (no replay) | **640** | **640** | 311 | 347 | 329 | 319 | **1,946** | **873** |
| Independent scratch linear | **640** | **640** | 331 | 329 | 325 | 309 | **1,934** | N/A |
| Frozen nonlinear composers | **640** | **640** | 377 | 343 | 339 | 329 | **2,028** | **0** |
| Independent scratch nonlinear | **640** | **640** | **602** | **584** | 339 | 336 | **2,501** | N/A |

The two role tasks were learned correctly across all five seeds. Novel conditional tasks and XOR compositions were the decisive failure. In particular, both XOR tasks remained around chance even with additional nonlinear capacity and current-task labels. Frozen composer did not master the new chain in a single seed; it performed *worse* than its larger-capacity scratch comparator on several non-XOR tasks. This fails the preregistered hard requirement of full six-task mastery on at least 4/5 seeds.

**Critical scientific distinction:** old knowledge retention in a frozen model is mechanically expected because old parameters/modules do not change. It has value as an engineering strategy, but **cannot qualify as lifelong understanding** if later skills do not reach mastery. Conversely, shared native weights were allowed to update without rehearsal and lost **873 previously correct heldout answers** (summed across each skill's acquisition-to-final decline, across five seeds). The scratch arms do not preserve old models, so old retention is N/A; independent models could retain skill snapshots only by storing a much larger portfolio.

## Gate-by-gate decisions

1. **Integrity PASS:** 5/5 pre-fresh Git blob locks, 17/17 tests pre/post, 5 seeds and 25 arm runs, raw data hashes and independent read-only checks.
2. **Source qualification PASS:** initial AGENT heldout 640/640 across five seeds, shared within transfer arms.
3. **Six-skill novel acquisition FAIL:** zero complete mastered chains in either frozen transfer arm, versus minimum four. The task difficulty was not silently reduced.
4. **Frozen retention PASS narrowly:** earlier correct answers unchanged, source Transformer and old task heads frozen and hash-invariant. Structural retention is not neural consolidation under shared plasticity.
5. **Learning-cost and marginal-mastery advantage NOT MET:** all trained tasks consume the same fixed 200 optimizer steps×32 each. The two XOR tasks lack mastery; therefore no valid first-mastery cost advantage exists. Even apparent gains on simpler tasks do not pass the joint gate.
6. **Plastic no-replay FAIL on retention:** 873 formerly correct answers lost. Its novel-task acquisition also failed.
7. **Capacity comparison NEGATIVE:** more parameters can improve some tasks, but nonlinear frozen transfer (2,028/3,200) did not match nonlinear scratch (2,501/3,200) and both missed XOR.

## Exact resource costs

The native base has **8,232 parameters**. Each linear route has **624**. Six frozen routes total **11,976** stored parameters. Each nonlinear composer has **3,362**; frozen source + five composers total **25,666** parameters. A hypothetical independent six-skill linear scratch portfolio would occupy about **53,136** parameters (6×[8,232+624]) if all independently trained copies were retained; the actual scratch run reports only individual acquisition, not such a deployed portfolio.

Each complete frozen chain spends **200 source steps + five ×200 novel task steps =1,200 optimizer steps per seed**, 32 supervised training presentations each = **38,400 cumulative presentations**, on 6×256=1,536 distinct current-task training example-label pairs (with the same 256 inputs reused under different target laws). Validation uses 96 labels/task, excluded from training-gradient count. Scratch linear also spends 1,200 steps across six independently initialized models; frozen composer and scratch composer use matched **1,000 new-task steps** each, with the frozen composer additionally paying **200 source pretraining steps**. The fixed budgets preclude claims of actual reduction in new-task optimizer cost. No user-visible speed estimate or compute cost independent of the measured local environment is implied.

## Next independent hypothesis: factor acquisition before composition

The result suggests, but does NOT prove, that training only on AGENT does not produce a sufficiently reusable decomposition of polarity, tense and verb effects for later XOR. The next research question should test **whether a reusable factor representation can first be learned from controlled, action-effect comparisons and then reused to acquire new relation laws without old-example rehearsal**.

Propose V40 only after a new prospective protocol: train a small shared factor encoder using **unlabeled paired perturbations** plus a carefully charged supervision budget; avoid directly providing the XOR teacher formula. Once acquired, freeze factor representations and train new rule combiners with identical current-task labels. Compare against an equal-capacity raw-input scratch model, a no-factor ablation, and a matched total-label/optimizer-budget alternative. Require multi-seed success on both XOR tasks *and* previous skill retention, and measure cumulative one-time factor costs, per-new-skill marginal costs and new parameter slots. Test counterexamples where the factor identity/semantics change, not just easy heldout rows.

No V40 training, results, general semantic breakthrough, or full original-repo CI pass is claimed here. **Keep PR #26 draft/unmerged.**