# Experiment #89 — Learn when to REUSE, PENDING or LEARN

**Status:** exploratory synthetic neural experiment; **failed the unseen-operation generalization gate**. No official N2.1, accepted F1 checkpoint or sealed examination was used. This is a distinct draft stacked on the observation experiment (PR #88).

## Research question

Can a trainable neural decision gate learn the three action labels **REUSE**, **PENDING** and **LEARN** from episodes of raw input/output observations plus predictions from an already trained and frozen JOIN module, then generalize to unfamiliar symbol pairs **and genuinely new operation families**?

**Yes, action labels are deliberately supplied during supervised *training*.** They are not supplied at evaluation. The observed input/output pairs are generated synthetically; features are computed from them, including one-hot symbols, within-example equality, symbol-index differences, and whether the frozen JOIN model predicts the outcomes. No explicit REUSE/PENDING/LEARN label is passed among input features.

## Design / resource limits

1. Train a ten-symbol primitive identity model for **200 steps**, verify identity accuracy, then freeze every foundation parameter.
2. Train a two-slot JOIN model for **500 steps** on 70 symbol pairs, verify its 30 withheld pairs, then freeze JOIN.
3. Train an order-invariant DeepSets-style neural gate for at most **32 epochs**. Each case is an episode of 1–14 observed two-symbol input/output pairs, with a supervised decision label.
4. Training: 2,400 balanced REUSE/PENDING/LEARN episodes. Operations underlying positive LEARN training examples: SWAP, duplicate-first, duplicate-second, shift-first, shift-second.
5. Validation: 360 episodes with disjoint symbol pairs but the same operation families; best checkpoint selected solely on validation accuracy.
6. Evaluation A: 600 episodes using withheld pairs and *known* operation families.
7. Evaluation B: 600 episodes using withheld pairs and *unseen* operation families: shift-both, swap-then-shift, constant-first, constant-last.
8. Each episode set reuses its fixed pool of 15 held-out symbol pairs; **600 episodes are not 600 independent input pairs**. All cases are generated, not sealed externally.
9. Negative PENDING training cases include one or two observations, random outcomes, and mixtures of conflicting operators.
10. The gate can **only recommend** an action. No LEARN action executes training, changes another network's weights, or promotes a checkpoint. No recursion, infinite simulation, web access, uncontrolled growth or autonomous experiment search.

## Local CPU execution

Command:

    python experiments/learned_decision_gate.py --seeds 20261113 20261114 20261115 --output results.json

Focused local checks:

    python -m pytest -q tests/experimental/test_learned_decision_gate.py

**Local result: five focused tests passed** (PyTorch 2.10.0+cpu). Full repository CI was **not** run independently; user GitHub Actions may be unavailable due to exhausted credits. Each independent seed resets weights and episode sampling.

| Seed | Dev accuracy | Known-family, unseen-pair accuracy | Unseen-family, unseen-pair accuracy | Unseen-family REUSE | PENDING | LEARN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261113 | 97.78% | 96.67% | **75.50%** | 100% | 98.0% | **28.5%** |
| 20261114 | 98.61% | 98.83% | **68.33%** | 100% | 97.5% | **7.5%** |
| 20261115 | 98.89% | 97.00% | **69.00%** | 100% | 97.0% | **10.0%** |

Each held-out evaluation contains 200 examples per class. Of the 200 true LEARN examples per seed, the model incorrectly selected PENDING **143, 185, and 180** times, respectively; no true LEARN example was classified as REUSE.

The previously trained foundation and JOIN fingerprints were bytewise unchanged for all three seeds. The frozen JOIN decoder retained 100% accuracy on its own 30 held-out pairs. The always-LEARN synthetic baseline achieves 33.33% on these balanced episodes; it is a deliberately weak baseline and not comparable with published continual-learning systems.

## Interpretation — negative generalization result

The model learned the three decisions on examples resembling its supervised training but **did not generalize the LEARN decision to truly unfamiliar operation families**. It mostly avoided falsely reusing a prior operation but overused PENDING, so it would block justified skill acquisition. **This does not pass the criterion for a reliable knowledge-management mechanism.**

The failure suggests the gate learned examples of known operation structures (especially simple one-slot modifications) rather than a general concept of when previous operations are insufficient and a coherent new explanation exists. The hand-engineered difference/equality features are an important limitation. Repeated episodes over the same small held-out pair pool also limit the strength of the evidence.

## What remains unresolved

- Raw evidence reliability and independent source verification are still supplied by a synthetic generator.
- The training labels come from the investigator; the model has not discovered what constitutes a useful learning decision by itself.
- LEARN is not tied to a trained and validated new operation; it is only a classification.
- A conservative false-learning cost, calibrated confidence, stronger baselines and truly independently sampled task families remain untested.
- Freezing the primitive and JOIN networks provides protected retention by design; no evidence yet that a shared-weight model can learn successive actual Mentra F1 and F2 without forgetting.
- This experiment was exploratory; the new-operation failure was observed before committing the protocol. Do not market the result as a blind preregistered examination.

## Next scientific action

**Do not merge, promote or authorize autonomous learning.** Preserve this failed test as a regression benchmark. Design a new, *separately preregistered* experiment where the learner must infer a generalizable consistency signal from independently generated observations; compare with an explicit fixed controller, and test on locked unseen families without updating the protocol after seeing results.

PR #85 (official N2.1), PR #86 (frozen primitive JOIN), PR #87 (synthetic summary-label gate), and PR #88 (observation + hand-coded controller) must remain distinct.
