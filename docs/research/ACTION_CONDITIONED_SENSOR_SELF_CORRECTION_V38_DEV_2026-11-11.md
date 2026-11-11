# Mentra V38 — action-conditioned sensor drift detection and adaptive recalibration

**Date:** 2026-11-11  
**Research phase:** development only, synthetic, five examined seeds (`56001`–`56005`)  
**Original breakthrough verdict:** **NOT ACHIEVED**. No protected seeds `56101`–`56105` were inspected. No V28–V37 protected seeds were used. PR #26 should remain **draft/unmerged**.

## Question and decision

V37 coupled a trained PyTorch sensor decoder to a causal-equation learner, but when the 28-channel observation map changed after world 1, its neural decoder silently made invalid predictions. V37 detected major out-of-domain sensor changes, but could only abstain; repeating sensor frames did not repair systematic errors. V38 asks:

1. Can an agent **act** on the environment, compare expected versus observed sensor signatures, and flag small shifts missed by global novelty detection?
2. Can it **recalibrate** perception using only controlled interventions and **without requesting hidden causal labels or replaying previous-world labeled examples**?
3. When is **reuse** of old neural weights more efficient than replacing them, under matched model capacity, action budget and optimizer steps?
4. Can the agent choose reuse vs fresh learning from available sensor-change evidence? Does the decision fail in ambiguous conditions?

The answer is positive but conditional. In familiar drift, **reusing** prior neural weights can save both action supervision and gradients. Under independent remapping, a fresh decoder wins. The cheap adaptive selector chooses correctly on both tested extremes but **fails** on intermediate drift.

## Explicit experimental privileges and architecture

- **Perception:** a supervised `28→48→7` tanh neural network with **1,735 parameters**, mapping continuous, mixed, noisy synthetic readings to seven explicitly named binary state variables. The equally supervised linear control has **203 parameters**. This is not the original MentraLM Transformer; **native MentraLM is not trained or integrated** in V38.
- **Source learning, every seed/arm:** 48 distinct seven-bit fully labeled sensor calibration states, **336 supplied labels**, **220 AdamW steps** and **49,280 bit-label presentations**, with 16 unlabeled source validation states and 64 source heldout scoring states. Four *additional* unlabeled repeat sensor frames calibrate a within-state noise tolerance. Source decoder and its 48×28 float source-reference bank are retained immutably.
- **World model:** five synthetic causal worlds in temporal order per seed, each with three exogenous variables, four endogenous binary equations, and repeated small truth-table motifs. Causal topology and variable identities are **provided**. Candidate rules permit at most two direct parents; all predecessor variables are controllable. Mechanisms are kept symbolically and cannot change after storage.
- **Controlled action supervision:** the experimenter can force **all seven variables** to an exact chosen bit vector. Every action produces an analog sensor frame. The agent knows each forced bit from its own action command; it is **not** shown the naturally produced (unforced) target bit or the world's structural equations. **Each controlled action is a separate physical intervention and is counted.** This extremely strong actuator interface is a key privilege; it is not realistic for unrestricted environments. Action-label availability does not mean zero effective supervision.
- **Drift detection:** the first four actions under the new sensor map repeat *exactly four previously calibrated source states*. The agent compares current 28-channel readings with stored readings for those same state IDs, using a threshold determined from four extra source-domain repeated frames. This catches shifts even when generic nearest-neighbor OOD detection or binary prediction mismatches miss them. Two or more large anchor deviations, or two OOD events, or two action-bit mismatches, trigger adaptation or abstention. No target-heldout labels are used for this decision.
- **Strategies:** (a) no update, (b) abstain, (c) clone and fine-tune the source decoder, (d) equal-capacity randomly initialized decoder trained from scratch, (e) deliberately permuted action-label negative control, (f) linear decoder control. All variants reuse the same previously learned causal family inventory and supervised source expense. **No previous-world labeled teacher examples are replayed.** Old neural weights and causal models are preserved by *copying/immutability*, not by solving shared neural parameter forgetting.
- **Adaptive strategy:** on the mean of four source-conditioned sensor signature differences, choose fresh initialization if mean Euclidean norm exceeds **3.25**, otherwise choose fine-tuning. This threshold was formulated and inspected on **development** conditions; it is not a calibrated reliability guarantee or an untouched confirmatory rule. Both branches use **32 fully controlled intervention states and 40 SGD steps**. All old source-reference observations remain stored for the detector; this is not a zero-memory setup.
- **World evaluation:** five worlds ×64 novel composed intervention evaluations per seed; 5 seeds = **1,600 scored outcomes** and 100 endogenous ground-truth equations. Per-node heldout contexts cannot be queried through the training observer. Scores are produced after learner inference. An abstained world counts **zero** in the full-denominator score; coverage is reported separately.

## Measured development results — exactly 5 seeds per arm

The table reports final five-world counterfactual predictions /1,600 and exact learned causal equations /100. Source 220 optimizer steps per seed are common to **every** arm. `Adapt steps` and `Forced actions` are **summed over all five seeds**, so 200 update steps means **40 per seed** and 160 forced actions means **32 per seed**. Every recalibration arm also uses the source calibration data, source-model memory and causal teacher queries, accounted separately.

| Sensor condition / strategy | Outcomes /1,600 | Exact equations /100 | Forced actions | Additional optimizer steps |
|---|---:|---:|---:|---:|
| Unchanged source map | **1,534** | 96 | 0 | 0 |
| Unchanged + detector probes | **1,534** | 96 | 20 | 0 |
| Moderate related drift, no adaptation | 1,365 | 87 | 20 | 0 |
| Related drift, fine-tune **40 steps**, 16 controlled states | **1,418** | 92 | 80 | 200 |
| Related drift, fresh decoder **40 steps**, 16 controlled states | 1,262 | 83 | 80 | 200 |
| Related drift, fine-tune **40 steps**, 32 states | **1,532** | 97 | 160 | 200 |
| Related drift, fresh **40 steps**, 32 states | 1,474 | 93 | 160 | 200 |
| Related drift, fine-tune **220 steps**, 32 states | **1,554** | 98 | 160 | 1,100 |
| Related drift, fresh **220 steps**, 32 states | 1,492 | 95 | 160 | 1,100 |
| Completely independent remapping, no adaptation | 672 | 40 | 20 | 0 |
| Independent remapping, fine-tune **40 steps**, 32 states | 1,344 | 86 | 160 | 200 |
| Independent remapping, fresh **40 steps**, 32 states | **1,554** | 98 | 160 | 200 |
| Independent remapping, fine-tune **220 steps**, 32 states | 1,503 | 96 | 160 | 1,100 |
| Independent remapping, fresh **220 steps**, 32 states | **1,554** | 98 | 160 | 1,100 |
| Independent remapping, intentionally shuffled action labels, 220 steps | 701 | 40 | 160 | 1,100 |

**Important:** the 1,534/1,600 unchanged reference is **not** full mastery, and learning cost does **not** decline strictly across all five worlds. Mechanism errors remain. The adaptive two-extreme strategies score 1,532/1,600 and 1,554/1,600 respectively but only on these inspected development seeds.

### The adaptive decision and its failure mode

| Shift scenario | Policy selected from four sensor signatures | Adaptive /1,600 | Equal-budget fixed controls |
|---|---|---:|---|
| Related drift (mixing perturbation SD 0.30) | Fine-tune, **5/5** seeds | **1,532** | Fine-tune 1,532; fresh 1,474 |
| Completely new mixing map | Fresh, **5/5** seeds | **1,554** | Fine-tune 1,344; fresh 1,554 |
| Intermediate drift (mixing perturbation SD 0.55) | Fine-tune on 3/5; fresh on 2/5 | **1,420** | Always fine-tune 1,418; **always fresh 1,475** |

In the intermediate setting, the policy's low-level sensor-distance threshold does not reliably reflect the *relative difficulty of reusing weights*. For seed 56002, adaptive scored 266/320 versus fresh 291/320; seed 56005, adaptive 252/320 versus fresh 292/320. These are **failures**, not reasons to alter the development threshold to maximize reported accuracy. The policy knows no ground-truth causal rules or future outcomes, but it is a hand-written decision rule, not an independently learned meta-policy.

Other descriptive controls (see compact JSON): planned versus random 16-action drift calibration did not show a consistent advantage; additional 220-step runs usually increased accuracy but not always; the deliberately wrong calibration labels did not restore generality. Across five development seeds, related-drift fine-tuning beat equal-step scratch by a total **58/1,600** at 32 actions and 40 steps. Paired per-seed improvements were `+20, 0, 0, +18, +20` scored outcomes. These five seeds are far too few to establish population-wide statistical significance or broad transfer.

## Resource and methodological accounting

For **each** 32-action / 40-step adaptive five-world chain, per seed:

- **Before world 1:** 48 source-labeled 7-bit sensor states (336 binary teacher labels), 220 SGD steps, 7,040 source examples sampled in minibatches (49,280 bit-label presentations). Source sensor-memory bank: 48×28 float32 measurements, plus four reference IDs, 16 unlabeled source novelty-validation frames, and four additional unlabeled source repeats. Source heldout scoring: 64 extra frames per seed, never used to update weights.
- **At start of world 3 (index 2):** 32 full-clamp interventions (224 *action-known* binary values), consisting of four repeated state anchors and 28 further designed states. 40 SGD steps ×32 minibatch samples ×7 bits = **8,960 action-bit presentations**. Additional decoder with 1,735 weights; original decoder remains immutable. Causal active queries: roughly 580 *across five seeds*, separately counted from forced calibration actions.
- **Across all five seeds:** 240 source-labeled sensor states, **1,680 distinct source bits**, 1,100 initial SGD steps; 160 full-clamp sensor-domain adaptation actions (1,120 action-known bit values), 200 additional SGD steps (total 1,300), and **44,800 additional action-bit presentations**, plus the distinct world-learning teacher interventions and their sensor frames. The four retained source anchors per seed rely on stored old source sensor observations; the scheme is **not zero-storage** and **does not prove a strictly decreasing five-world resource curve**.
- There is no information leakage from future world equation answers into `adapt_decoder`: it receives only measured analog sensor responses and commanded action bits. The hidden simulator calculates the result of each full-clamp intervention to render a frame, but because every state bit is forced, the observed binary state equals the commanded state regardless of the world's equations. This is explicitly unit tested against two different causal worlds with the same commands.
- Scoring consults simulated world equations only *after* selecting an equation; old-world retention scoring is read-only and not part of any gradient or strategy selection. Immutable models' apparent "no forgetting" is not neural stability–plasticity under continual updating.

## Debugging and replication integrity

**Critical corrected coding regression:** during early V38 development, a broad textual edit unintentionally changed `linear=(arm=='shift_tune_linear_32')` into a **non-empty tuple**, which is always truthy in Python. Consequently some preliminary V38 experiments used **203-parameter linear decoders across ALL arms**, despite being incorrectly discussed as neural. Those preliminary 203-parameter results are **invalid for claims about neural transfer** and are **excluded from every final numeric table and compact record**. All final five-seed arms were rerun after restoring the correct explicit Boolean, and every final non-linear source reports **exactly 1,735 parameters** (explicit linear control only: 203). The regression suite includes a test specifically designed to prevent that bug. Do **not** reuse the earlier provisional V38 neural scores.

**Other diagnostics:** after inspecting a two-seed initial pilot, broad feature-nearest-neighbor novelty and action bit mismatch alone failed to flag some small drifts. Replacing it with four exact action/state-conditioned sensor fingerprints detected both drift types on all five development seeds and gave no false alarms on unchanged-map counterparts. This is a **development-selected monitor**, not proof it works on unseen real hardware or sensor types. Paired V38 runs were verified for deterministic numerical replay after the final code patch.

**Tests:** `OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -v` on the *reconstructed local research subset* gave **106/106 passing**, including **26 new V38 regression tests**, and historical V32–V37 tests. Deliberate forgetting/false-mastery injection forces a failure; invalid experiment seeds and heldout-context teacher queries raise errors; supervised source budget and 1,735-vs-203 parameter guard are asserted. An initial run missed one pre-existing benchmark script in the copied local checkout (environment packaging error); copying that exact script from the existing verified local V36 subset resolved it and produced 106/106. **The full original private-repo test suite, authenticated clean checkout and remote GitHub Actions were not executed.** Do not overstate local subset coverage.

**Reproducible commands**, from a research checkout with the required V36/V37 modules and PyTorch:

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m mentra.action_calibration_v38 --output /tmp/v38_adaptive_dev.json --arms adaptive_drift_32 adaptive_remap_32 adaptive_mid_32 mid_tune_32 mid_scratch_32
```

Four corrected development cohort JSONs and their SHA-256 values, compact per-seed results, exact local source/tests, test output, optional binary weight roundtrip packages, and checksum verification are supplied in the separate evidence archive. Historical V28/V46 negative conclusions, V36 out-of-family falsification failures, and V37 native-neural limitations are unchanged.

## Next falsifiable milestone (V39)

Build a **budget-aware self-evaluation policy** that trains both candidate adapters under tightly accounted budgets and uses independently chosen *new controlled actions* to compare which candidate predicts action-known states more reliably. Then test it against (a) the 3-category V38 conditions without retuning and (b) a stronger heldout shift family and newly protected seeds. Require the selection gate to beat a *constant fresh* baseline **after charging every diagnostic action and gradient step**. If it does not, the simpler constant fresh strategy should win. Add targeted causal counterexample queries that challenge old world equations rather than accepting any unique in-grammar model uncritically.

**Conclusion:** V38 demonstrates action-grounded observation-change detection and conditional sensor recalibration with real neural parameter updates, while quantifying when **reuse helps** and when **reuse hurts**. It is still a synthetic, privileged, modular research prototype—not a model with deep general understanding, autonomous concept invention, complete no-forgetting or the original five-skill joint breakthrough.
