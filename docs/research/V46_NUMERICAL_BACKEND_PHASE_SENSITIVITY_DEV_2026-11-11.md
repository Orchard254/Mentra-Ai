# V46 numerical backend phase isolation — development diagnostic (2026-11-11)

**Scope:** Exact, SHA-1 Git-blob-verified V46 native dependencies from the Mentra research branch, **development seed 64703 only**, Python 3.13.5 and PyTorch 2.10.0+cpu. This is not the historical Python 3.12.14/PyTorch 2.15.0+cpu runtime; its availability in the current offline container is blocked. The historical V46 gate remains **FAILED**, the existing V47 repair result remains development-only, and protected seeds `64801`–`64805` were not opened.

## Why this experiment

The historical V46 diagnostic recorded zero answers for `source_feedback` on development seeds 64701–64703. The most recent exact-source V46/V47 gate found **264 correct / 384 answered / 1,920 possible**, all arising from seed 64703. It *correctly failed* the historical reproduction condition even though V46 and V47 native baseline arms agreed identically, the V47 repaired arm reached 3/3 full chains, and all nine native integration tests passed.

This experiment tests whether computational backend choices alone can change the V46 pretrained result in the same current PyTorch version, and **which training phase** is responsible.

## Locked method

- The diagnostic first checks **10 original dependency files against their exact Git blob SHA-1 hashes**, including `mentra/model.py`, `mentra/native_relational_chain.py`, and `mentra/native_verifier_feedback_v46.py`. A mismatch stops execution. No native source or original experiment code is modified.
- V46 seed `64703` only; original train/validation/test split, source/pretrained weight initialization, 200 source optimizer steps, 300 feedback factor optimizer steps, 512 action-triplet records, 512 pairwise verifier records and original downstream affine solver.
- Cross **three** separately controlled conditions (each on/off): `torch.backends.mkldnn.enabled` during source training; during factor training; and during downstream evaluation, giving **8 measured combinations**. Each source model is independently initialized and trained; factor heads are independently initialized for each paired condition and share no trained weights between arms.
- All factor labels remain absent from the learner's training; only action IDs and existing same/different feedback are used. Task labels are queried as in the historical synthetic downstream solver. The true factor states are used **for post-hoc diagnostic scoring only**.
- Use two CPU threads. This is a deterministic dev diagnostic **within the tested runtime**, not a claim of cross-version numerical equivalence.

## Result: source training is the sensitive phase

| MKLDNN during source training | MKLDNN during factor training | MKLDNN during evaluation | New-task correct / answered / possible |
|---|---|---|---|
| Enabled | Enabled | Enabled | **264 / 384 / 640** |
| Enabled | Enabled | Disabled | 264 / 384 / 640 |
| Enabled | Disabled | Enabled | 264 / 384 / 640 |
| Enabled | Disabled | Disabled | 264 / 384 / 640 |
| Disabled | Enabled | Enabled | **128 / 128 / 640** |
| Disabled | Enabled | Disabled | 128 / 128 / 640 |
| Disabled | Disabled | Enabled | 128 / 128 / 640 |
| Disabled | Disabled | Disabled | 128 / 128 / 640 |

In both source-training conditions, original AGENT source-task validation is **96/96**, old source test is **128/128**, and the pretrained downstream learner does **not** complete a full six-task chain. V46's strong scratch-feedback control separately achieves **640/640** under both all-on and all-off settings.

With source MKLDNN enabled, downstream stages cover AGENT and PATIENT perfectly, partially answer NEGATION_SWITCH (**70/128**) and VERB_SWITCH (**66/128**), and abstain on TEMPORAL_XOR and COMPOSED_XOR. With source MKLDNN disabled, AGENT and PATIENT still answer **128/128** each, but **all four later stages abstain**. Note that new-task totals exclude AGENT; hence 264 versus 128. Neither result justifies a full-chain success claim.

The two source-training states yield different SHA-256 hashes of the **native pretrained parameters and source route**, even though both retain perfect old-task accuracy. Once one of those source states is chosen, toggling factor-stage or evaluation-stage MKLDNN does **not** change downstream predictions in this experiment. Enabling `torch.use_deterministic_algorithms(True)` alone also left the default 264/384 unchanged; disabling MKLDNN was the consequential switch here. Source training thus has a measurable numerical sensitivity that subsequent factor learning amplifies into different binary acceptance/abstention outcomes.

**What this does NOT establish:** MKLDNN has not been proven to be the cause of the historical zero-coverage report, and we have not reproduced PyTorch 2.15.0+cpu. The on/off source states are both imperfect on new skills, and the sensitivity is observed on **one development seed**, not fresh confirmation. It could reflect different floating-point kernels/optimizer trajectories; the exact causal numerical mechanism remains undetermined.

## Validation and negative controls

`tests/test_v46_backend_phase_diagnostic.py` contains seven tests: strict one-development-seed guard; explicit protected/fresh-seed refusal; all-8-phase completeness and uniqueness; detection of injected factor-stage and evaluation-stage effects; and exact source-hash verification with an intentionally forged blob that must be rejected. Both previously known seed 64703 outputs (264/384 with all-on and 128/128 with all-off) were independently reproduced in direct two-arm V46 runs. The original full V47 integration suite is rerun as a combined regression gate and its test output saved separately.

## Reproduce on an exact source checkout

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest tests.test_v46_backend_phase_diagnostic -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.diagnose_v46_mkldnn_phases --seed 64703 --output artifacts/v46_backend_phase_dev_64703.json
```

Full per-combination records and stage scores are in `docs/research/V46_NUMERICAL_BACKEND_PHASE_RESULTS_2026-11-11.json`. Historical V46 and V47 locked performance reports remain unchanged.

**Next hard gate:** Obtain the original Python 3.12.14 and PyTorch 2.15.0+cpu runtime and run the unchanged historical development protocol, recording backend flags plus source weights and factor-channel variation. Compare old and new source checkpoints and their features. Do **not** open protected seeds or claim source pretraining is now more efficient than scratch.
