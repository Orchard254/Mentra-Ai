# Mentra V0.15 — Training-gradient interference audit

**Status: diagnostic only; no optimizer training, new model checkpoint or promotion.** Official stable student remains V0.3. The full experiment uses existing V0.10 research checkpoints and V0.14 **training-only** sentence examples. Its sole purpose is to investigate a plausible contributor to V0.13–V0.14 forgetting.

## Question and constraints

Do answer-token gradients for new two-event skills locally conflict with gradients for older QA, grammar and event-order skills? If so, is that interference stable across checkpoints and minibatches?

- Checkpoints: unchanged V0.10 contrastive seeds 1012 and 1013 (paired with V0.14 **training** lexicons 1412 and 1413). SHA-256s verified before and after.
- Primary protocol: `BENCHMARK_V0.15_PROTOCOL.json`, frozen **before running the gradient analysis**, git commit `13224c6f0ffa059694e5aa17d2c03e78c38cda50`, internal SHA-256 `55947abd07ab1824f2f3011293722a8d5eb33a18a5dd01629edfc2ed0b48ac12`.
- Four new skills × eight old-role gradient targets × three deterministic minibatch repetitions per checkpoint. Each gradient is for **mean answer-byte cross entropy**, with batch size 16 and identical token-supervision logic to historical training.
- Only **train splits** are used. The previously exposed validation sets and the still-independent final tests are **not scored**. Data generation may allocate older lexical split tables, but evaluation examples from them are not used. No learned weights are saved.
- A dot product below zero predicts that a sufficiently small **vanilla SGD** step along the new-task gradient would locally increase old-task loss on the *fitted minibatch*. It does not predict actual **AdamW** dynamics, longer training, or sequence-level task accuracy.

## Primary directional results (three repetitions × four new roles = 12 paired measurements per old role and checkpoint)

| Previous skill | Seed 1412 negative gradient dots | Seed 1413 negative gradient dots |
|---|---:|---:|
| Original QA: Who? | 8/12 | 0/12 |
| Original QA: Action? | 12/12 | 1/12 |
| Grammar: Who? | 6/12 | 0/12 |
| **Grammar: Action?** | **8/12** | **11/12** |
| Order: First actor | 12/12 | 2/12 |
| Order: Last actor | 12/12 | 0/12 |
| Order: First action | 3/12 | 0/12 |
| Order: Last action | 1/12 | 7/12 |

Grammar-action mean gradient cosines were **−0.106** and **−0.158**, respectively. Their negative orientation is visible in both checkpoints, but other roles vary widely in sign. These are **correlated minibatch measurements**, not 24 independent experiments and not an estimate of generalization success.

## Measurement problem detected in the original virtual step

The frozen primary protocol simulated a virtual SGD step of `0.005 ×` the **raw, unclipped** new-task gradient. With gradient norms often dozens of units, that perturbation was too large for a meaningful first-order approximation. The old-training loss increased by several units even where the local gradient dot product predicted a decrease. **These large-step measured deltas must not be used as evidence of the natural forgetting mechanism.** The untouched raw report is retained in `benchmarks/v0.15_gradient_diagnostic.json` so the problem remains auditable.

## V0.15b: separately frozen *post-hoc* step-scale calibration

After observing the excessive step, we explicitly designed a **post-hoc calibration**, not an independently preregistered confirmation. The smaller virtual update first clips the full new-task gradient to L2 norm ≤ 1, then applies a **0.001** SGD step. The follow-up protocol `BENCHMARK_V0.15b_CALIBRATION_PROTOCOL.json` was committed **before running the calibration**, git commit `2bd11e99fa6569ad0e7224cae590e832e33de52c`, internal SHA-256 `823ad26b89b1ef9211db7751417c3f97aa5a791c9d519d2bfdb4abe945792b17`.

The calibration measures the change in loss on both (a) the same old **training** minibatch that supplied its gradient and (b) a disjointly sampled old **training** minibatch. The latter is a stochastic sensitivity check, **not** a held-out independent final evaluation.

| Old role / checkpoint | First-order prediction matches same-batch loss-change sign | Prediction matches other train-batch loss-change sign | Mean other train-batch loss change |
|---|---:|---:|---:|
| Grammar Action, seed 1412 | 12/12 | 3/12 | −0.000800 |
| Grammar Action, seed 1413 | 12/12 | 8/12 | −0.000007 |
| First Actor, seed 1412 | 12/12 | 9/12 | +0.002300 |
| First Actor, seed 1413 | 12/12 | 10/12 | −0.000971 |

**All 48 same-minibatch signs match**, as expected when the step is small enough for a first-order approximation. That is an internal numerical consistency check, **not an independent validation of a forgetting mechanism**. Results on different training examples vary substantially—especially grammar-action, which can even change mean sign across fit versus probe batches. Other minibatches and optimizers might behave differently.

## Interpretation

**Verified observations:** Locally adverse new-versus-old gradients occur; grammar-action conflict is present under both source checkpoints. Older first-actor conflict is not stable across the two sources. A small gradient-normalized step restores numerical agreement on the fitted batch; this does **not** consistently transfer to another training minibatch.

**Hypothesis (unverified):** Some of Mentra's earlier forgetting may result from task-gradient interference compounded by noisy minibatch composition, limited replay, and the small model's capacity. We did **not** demonstrate that the observed gradient geometry *caused* the earlier V0.14 regression.

**Decision:** Do **not** introduce complex gradient projection/surgery, scale parameters, use a GPU, or promote a new model. The next bounded training experiment should compare an ordinary replay baseline with a **simple, budget-matched gradient-norm clipping and minibatch-balance intervention**, with fresh validation families and still-untouched final test data. Require per-role QA/grammar/order safeguards, not averaged retention. Freeze the design before training; stop if the pilot cannot retain existing skills.

## Reproduce / verify

After restoring the full V0.10 archive and cloning current code:

```bash
python -m pytest -q tests/test_gradient_interference_v015.py tests/test_gradient_step_calibration_v015.py
python -m mentra.gradient_interference_v015 --protocol BENCHMARK_V0.15_PROTOCOL.json --report benchmarks/your_primary_reproduction.json
python -m mentra.gradient_step_calibration_v015 --protocol BENCHMARK_V0.15b_CALIBRATION_PROTOCOL.json --report benchmarks/your_calibration_reproduction.json
```

Source checkpoint hashes:

- V0.10 seed 1012 contrastive: `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`
- V0.10 seed 1013 contrastive: `aa97de83435a275d63343a7e83bfe35e91700a13be344a0da1090d27efd9c080`

For auditability, primary report SHA-256: `ce441780866829f0c3f79a5e6956da5fce5187537aedd18e665361376a4d8fed`; calibrated report SHA-256: `40cd19f91cd5f946688e7cbe227f0ced3f42d51db8b694e2445ecee05b9f0601`.

**Tests:** 126 collected and **126 passed across five separate test processes**: 44 + 30 + 12 + 19 + 21. An earlier combined group timed out; this is *not* claimed as one uninterrupted full-suite run.

**Artifacts:** Source, frozen protocols, tests, report and both machine-readable JSON files live in GitHub. No new model binary or Library archive is needed because all virtual steps restore the original parameters.
