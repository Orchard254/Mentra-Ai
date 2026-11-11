# Mentra V37 — learned sensor representation connected to causal world induction

**Date:** 2026-11-11  
**Status:** DEVELOPMENT-ONLY INTEGRATED PROTOTYPE; ORIGINAL MENTRA BREAKTHROUGH **NOT** MET  
**Existing work:** V35 bounded reuse of a neural task readout; V36 symbolic world-model induction. V37 joins a *new trained neural sensor decoder* to V36's read-only symbolic causal library; it does **not** directly transfer V35's pretrained operator weights. Do not describe this as full original MentraLM integration.

## Hypothesis, falsifiability and protocol

Can a PyTorch neural representation learned from **labeled analog observations** allow a separate symbolic learner to identify causal mechanisms and predict novel intervention outcomes **without being handed the true target bit during world learning**? Does calibration correctness matter, and can the pipeline refuse out-of-domain observations instead of returning unjustified confident predictions?

- Five **new development** seeds: `55801`–`55805`, each generating five ordered, seven-variable binary causal worlds from a previously specified family of two-parent truth-table equations. Twenty mechanisms/seed, 100 total. World generators are independent of prior V36 experiment seeds. All 25 worlds are development, **not** independent fresh-seed confirmation. V37 protected seeds `55901`–`55905` were **never executed**. Previous V28–V36 sealed seeds were not touched.
- Three exogenous roots, four endogenous nodes; causal ordering, node identities, candidate arity (at most two parents), mechanism prior inventory and the ability to clamp **all predecessor variables** are supplied. Five worlds per seed reuse latent truth-table motifs. Strong feedback is still available: each intervention produces a full simulated sensor frame containing the seven variable states, but the blind trainer reads only the inferred target bit for that query.
- A fixed, randomly mixed, nonlinear **28-channel synthetic observation mechanism** maps seven binary latent values into continuous sensor readings. Four of every 28 channels have a squared nonlinearity. Measurement noise is simulated at standard deviation `0.025` in normalized sensor units. The projection is known to the generator but not the learner.
- **Explicit neural supervision before the world chain:** 48 distinct seven-bit states, with all seven labels, teach a `28→48→7` tanh MLP sensor decoder (220 AdamW optimizer steps, 32-sample minibatches). This means **48 labeled source episodes, 336 unique teacher-supplied binary labels and 49,280 bit-label presentations *per seed***. Source supervision is not emergent concept discovery. A separate 16-state *unlabeled* calibration-validation split determines a distance-based novelty threshold. A disjoint 64-state sensor test is used for score reporting only. Source calibration has no V37 world teacher query/answer transcripts.
- All world-inference learners use the existing V36 active query selection (`reuse_active`) and its generic 0/1/2-parent grammar, retaining only inferred truth-table templates between worlds, **not** old-world labeled teacher examples. Both the sensor decoder and earlier world equations remain frozen and are retested read-only. The **native MentraLM Transformer is not updated at all** in V37.
- The V37 **blind inference function** receives an observer exposing only `seed`, `index` and `query(node,context)`; it never receives causal equations, known oracle labels, or heldout outputs. Truth is consulted by the harness **only after the hypothesis is selected**. Local heldout context splits remain exclusively outside the training-teacher interface. An oracle ground-truth-bit arm is used only as an upper-bound control.
- Each seed/world gets 64 deterministic *evaluation-schedule* compositions of root and internal interventions for downstream scoring. These **evaluation interventions are never fed back into fitting**, but their individual binary contexts can overlap some current training contexts; this is not an all-input-coordinates-disjoint test. The finite binary state variables and recurring mechanisms are supplied. A 64-state heldout source sensor test is separate from its 48 labeled and 16 unlabeled validation source states. No posthoc test tuning was done on V37 protected seeds.

## Five-seed measured results (final blind-inference implementation)

**Denominators:** 25 worlds ×64 combined intervention outcomes = 1,600, and 25 worlds ×4 causal equations =100. Where a guard **abstains**, its world is counted as zero correct in the full-denominator figure, rather than quietly dropping it. Report *accepted-world coverage* separately.

| Arm | Correct counterfactual outcomes /1,600 | Exact *accepted* equations /100 | World teacher queries | Sensor frames | Worlds accepted /25 |
|---|---:|---:|---:|---:|---:|
| Oracle exact latent states (upper bound) | **1,600** | **100** | 594 | 0 | 25 |
| Neural decoder + causal induction | **1,573** | **98** | 604 | 604 | 25 |
| Trained linear decoder + causal induction | 1,571 | 97 | 604 | 604 | 25 |
| Neural confidence-triggered repeat observations | 1,573 | 98 | 604 | 612 | 25 |
| Neural *three frames for every query* | 1,573 | 98 | 604 | 1,812 | 25 |
| Neural confidence gate, abstain on unresolved low-confidence readings | 1,344 | 98 | 604 | 604 | 21 |
| Neural decoder calibrated with shuffled labels | 145 | 2 | 614 | 614 | 22 |
| Untrained random decoder | 148 | 3 | 651 | 651 | 21 |
| Sensor projection changed after world 2, no recalibration | 741 | 42 | 620 | 620 | 24 |
| Same sensor change + novelty-based abstention | 613 | 38 | 637 | 637 | 10 |

**Key observations:**

1. A correctly calibrated neural sensor supports learned mechanism reuse across 25 novel synthetic worlds, recovering 98/100 equations without reading binary teacher output in the world-learning interface. Source test decoder scored **2,231/2,240** bits on 64 entirely source-unlabeled states/seed (5×64×7). But a trained **linear** decoder with exactly the same supervised calibration budget scored **1,571/1,600**; no unique representational-depth benefit is demonstrated.
2. Shuffling labels while retaining the same supervision/architecture/220-step schedule reduces world prediction performance to **145/1,600**. An untrained decoder scores **148/1,600**. This supports a genuine dependency of the causal model on correctly learned sensor semantics. For these two negative controls, some future worlds cannot be fitted by any allowed mechanism and are conservatively counted as abstentions; these final numbers supersede preliminary runs that wrongly carried a stale contradicted candidate.
3. A mere **two** incorrect decoded binary outcomes in the 604 world-training queries of the standard neural arm led to **two** incorrect causal mechanisms and 27 failed novel composition predictions. At seed `55804`, world 1, node 4, local input-context bits `1100`, the model incorrectly predicted 0 for the true 1, with predicted probability `0.41095`. At seed `55805`, world 1, node 6, context bits `001011`, it predicted 1 for true 0 (`0.54175`). These values are *posthoc debugging diagnostics* and never drive optimization. They show a causal-system amplification of perception errors.
4. Two additional sensor frames on every question (triplicate arm) **did not correct** those systematic decoding mistakes. It tripled sensor observations (**604→1,812**) without improving the 1,573/1,600 score. Low-confidence-only repeats (**604→612**) also did not improve the outcome.
5. A conservative neural confidence gate withheld all predictions for **4 of 25 worlds** (16% abstention) and scored **1,344/1,344 on the 21 accepted worlds**. It rejected the two incorrect worlds, but also withheld two worlds that the unguarded arm scored correctly. This is a posthoc development **selective-prediction accuracy/coverage tradeoff**, not an external confidence calibration guarantee.
6. A simulated **unannounced sensor-system change** at world 2 (independent mixing matrix) cut the unguarded pipeline to **741/1,600**. Using a novelty-distance threshold fixed only from source calibration observations, the guard withheld all **15 changed-sensor worlds**, and none of the **10 unchanged-sensor worlds**. In its 10 accepted worlds it scored **613/640**, but it did not recover or understand the new sensor mapping. Its full-denominator result is 613/1,600 *because 15 worlds are abstained*, not because it tried and failed them all.
7. Learning cost **does not decline monotonically across the five worlds**: e.g. the standard sensor arm for seed 55801 required `[24,24,24,21,24]` world teacher queries. Across five seeds, the neural pipeline required **604 world queries +240 separately labeled source calibration episodes**, **1,100 source optimizer steps**, **1,680 distinct labeled source bits** and **246,400 supervised source bit-label presentations**. A stronger native neural continual learning target must account for all these costs. V37 does not prove lower total compute or label cost than symbolic access to true states.

## Regression fixes discovered during implementation

**V36 fail-closed correction:** `mentra/causal_world_v36.py` used to leave `selected` pointing at a previously favored equation when a later current-world label eliminated **every** remaining candidate. Despite setting verdict=`out_of_family`, it could return the now-refuted equation. The corrected path clears `selected=None` and `confidence=0.0`. A new targeted regression test feeds exactly two observations such that two initially plausible candidates are both contradicted on the second. Both must be rejected. The historical V36 10-seed **in-scope summary statistics were re-executed after this change and matched their archived integer values in all seven policies**. The bug mostly affects truly out-of-family or miscalibrated-sensor controls; those controls were rerun under the corrected logic.

**Training/evaluation interface separation:** V36's `infer_node` fits a model and then scores against `world.equations` within the same function. V37 adds `infer_node_blind`, which accepts only the observation interface and returns a candidate for later external scoring. A focused test verifies it selects the same model and number of current-world questions as the original V36 oracle function when feedback is accurate. This removes a potential experimental answer-leakage path; the private simulation harness still holds the actual world for generating observations and measuring metrics.

**Persistent state:** PyTorch decoder parameters + frozen calibration sensor-reference buffer (48×28 floats), compact prior truth-table counts, and learned immutable equations are retained. No previous-world examples are replayed; retained equations do not change by construction, **not** through a solution to neural catastrophic forgetting. The original neural source and learned decoder remain frozen across the five worlds. All source and per-world validation costs are tracked separately.

## Reproducibility and integrity

Validated local environment: Python 3.13.5, PyTorch 2.10.0+cpu, `OMP_NUM_THREADS=2`. V36 imported base file was verified byte-identical to its GitHub blob *before the documented V36 fail-closed patch*. No Github Actions/remote CI and no entire original Mentra repository suite executed. Local V32–V37 integrated subset: **80/80 tests passed**. This includes 24 new V37 tests, 1 new V36 targeted regression and the 55 previously existing V32–V36 tests. Failure-injection tests include forgetting, failure to master a world, heldout sensor-context queries, protected seed rejection, and deliberately shuffled sensor labels.

Reproduction commands from the repository root with PyTorch installed:

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 python -m mentra.sensor_causal_bridge_v37 --output /tmp/mentra_v37_dev.json
```

The entire branch may contain tests with additional dependencies, so the first command is a **local subset command**, not a claim of a complete upstream CI pass. The evidence archive includes this session's exact local V37 source/test, V36 bug-fix patch, model-level debugging observations, full per-seed/arm records and complete local integration-test log. Source tests can be run with `PYTHONPATH=.` from a reconstructed local subset as done here.

## Goal adjudication and next milestone

**Achieved in this prototype:** supervised neural sensor decoding coupled to independent causal mechanism induction, active queries and prior reuse; correct source-label causal controls; read-only immutable model retention; useful limited uncertainty gates under sensor corruption and explicit domain change; tests demonstrate blind fitting and fail-closed rejection.

**NOT achieved:** autonomous discovery of new variables or arity, open-world falsification beyond 2-parent grammar, efficient self-supervised perception with scarce source labels, adaptive recognition/repair of a changed sensor map, updating the *original* native MentraLM continually, retaining learned old neural skills during such updates, strictly declining per-skill resource use, 100% five-skill mastery or independent protected-seed replication. This result cannot be labeled general intelligence, real-world causal understanding, or the original Mentra breakthrough. The two wrong causal equations in the ordinary neural arm alone violate complete mastery.

**Recommended V38 direction:** use predicted causal constraints and active interventions to **correct mistaken perceptual interpretations** before accepting a new mechanism; then test unannounced sensor drift with explicit recalibration-budget controls and smaller labeled source budgets. It must permit abstention when no credible mechanism fits, and compare with linear, scratch-only and independent-world baselines at equal total supervision and compute. Do not open protected V37 seeds until protocol and acceptance gates are fixed in advance.
