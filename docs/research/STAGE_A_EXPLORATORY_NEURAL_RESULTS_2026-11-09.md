# Mentra Stage A — first owner-authorized exploratory neural experiment

**Run date: 2026-11-09. Verdict: LIMITED_TRANSFER_EVIDENCE; ROBUST_RELATIONAL_GENERALIZATION_NOT_DEMONSTRATED.**

The user explicitly approved Stage A CPU training in this conversation. A separate pre-run preregistration was committed **before the first optimizer step** at commit `647f0f19acb60719250af2fedb9b95e6adf9c909` (`docs/research/STAGE_A_OWNER_APPROVED_PREREG_2026-11-09.md`). No frozen Foundation V1 baseline, gate, checkpoint, threshold, or Stage B continual-learning protocol was modified or run.

## Actual run, not a projection

- Python 3.13.5, torch 2.10.0+cpu, CPU with 2 threads, deterministic PyTorch algorithms. Dataset source and model code were SHA-256 locked in the preregistration.
- Seeds **5201, 5202, 5203**, two matched neural arms: actual modular-affine relationship labels (source) versus identical demonstrations, queries and batch ordering with fixed class-balanced target shuffling (negative control). Each pair has identical model initialization within seed.
- AdamW learning rate 0.001, weight decay 0, no scheduler or clipping, cross-entropy; 8 full epochs, no early stopping or hyperparameter changes. 162 batches of 64 per epoch, no mixed demonstration-count batches.
- **All 6 runs completed**. **7,776 real optimizer updates**; **497,664 actual training example presentations**; **36,864 development predictions** (4 check points x 1,536 cases x 6 runs); wall time **40.446 seconds** including initial materialization and development evaluation. Six models with 16,588 parameters each initialized/trained; no checkpoints were promoted.
- All development evaluations were on the **public selection 16 coefficient-pair families**. The 20 public reserved families were not scored or used as terminal. No cryptographically sealed confirmation exists.

## Final development results (after epoch 8)

| Seed | Arm | Overall /1536 | Familiar g0/g1 /768 | New layout h0/h1 /768 | 3 demos /768 | 6 demos /768 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5201 | source | 23.63% | 34.11% | **13.15%** | 20.70% | 26.56% |
| 5201 | scrambled | 7.16% | 9.64% | 4.69% | 8.20% | 6.12% |
| 5202 | source | 25.26% | 36.72% | **13.80%** | 16.54% | 33.98% |
| 5202 | scrambled | 8.85% | 9.24% | 8.46% | 9.11% | 8.59% |
| 5203 | source | 30.53% | 49.09% | **11.98%** | 18.49% | 42.58% |
| 5203 | scrambled | 6.51% | 7.03% | 5.99% | 7.03% | 5.99% |
| **3-seed mean** | **source** | **26.48%** | **39.97%** | **12.98%** | **18.58%** | **34.38%** |
| **3-seed mean** | **scrambled** | **7.51%** | **8.64%** | **6.38%** | **8.12%** | **6.90%** |

New-layout paired source-minus-negative advantages, percentage points: **+8.46**, **+5.34**, **+5.99** (mean **+6.60 pp**). Nominal 12-symbol chance accuracy: **8.33%**. Exact symbolic (untrained) affine inference reaches 100%; copy-last on this V2 development split: **23.44% familiar** and **7.81% novel**; source-train exact-signature lookup abstains on all development inputs.

Initial (epoch 0) untrained models score approximately **8.3%** overall and new layouts. At epoch 8, source-arm **pre-update in-sample training accuracies** are **50.38% / 59.25% / 53.85%** for the three seeds, substantially above the new-layout scores; scrambled arm is near 10%. Six-demo aggregate performance exceeds three-demo performance (34.38% vs 18.58%), indicating input-format/example-count sensitivity.

## Scientific interpretation

**What has been demonstrated:** This small CPU neural model can update weights on actual example-to-query arithmetic relationships and substantially beat a paired scrambled-target control on *public development* families, particularly if demonstration layouts are familiar. Even on new layouts, a modest positive source-minus-control difference appears in each of three seeds.

**What has NOT been demonstrated:** Reliable arithmetic abstraction, layout-independent generalization, new-domain understanding, representation reuse versus a *meaningful unrelated-pretrained* neural base, lower marginal cost for new skills, replay-free retention, or any five-skill lifelong-learning breakthrough. The scrambled-target negative control is not a scientific substitute for a matched unrelated-task learned backbone. The original frozen Foundation V1 learning/retention gates remain untested in this new phase.

**Decision:** Exploratory training made a real difference, but **do not promote architecture or tune from these public development cases as though they are a confirmatory test**. Main bottleneck is fragility to changed demonstration geometry: **39.97% familiar vs 12.98% new**. A second preregistered study should vary lawful input geometry during training (source and negative control matched), add meaningful unrelated-pretrained and scratch comparators, and use a genuinely independently held terminal test. Stage B zero-rehearsal retention remains separate.

## Reproducibility and integrity

- Preregistered Python runner SHA-256: `e2e0ae61c4d0e89a7f9daee59fe73774999aa778e83fe84e3cd618772bbc8bb1`.
- Raw result JSON SHA-256: `397a109340315bdfe07a7eeec0a8b7329c417ff2c78cae8cfdaf30db5f5e2685`; contains every seed, arm and checkpoint, optimizer step count, exposure count, initialization hash, final weight hash, per-epoch loss/accuracy, and source/negative development strata.
- Independent result integrity check verified all 6 runs completed; per arm per seed **1,296 steps / 82,944 exposures / 6,144 development predictions**; each seed's pair of arms has identical initialization fingerprints; all 24 developmental checkpoint records at epochs **0,2,4,8** have complete denominators.
- Before execution, mounted research module tests **59/59 passed** (includes new experiment runner smoke tests), and the saved source matched the preregistered hash. These were targeted tests in a mounted research workspace, **not the full original Foundation repo checkout**.
- Full exact local runner and raw output are preserved as conversation artifacts and were subsequently committed byte-for-byte to the research branch (see archive section below).
- GitHub Actions was not used; the research workflow stays manually dispatched due to the user's lack of Actions credits.


## Exact research artifacts now committed (2026-11-09)

The preregistered learner runner, raw source-file unit test and full six-run results are now present on **the same draft research branch**:

- `mentra/stage_a_authorized_experiment.py` — git blob **a7ce3e6cf02aacaf4c8d7878ce1d5a404e4b6673**, matching the preregistered local runner SHA-256 `e2e0ae61c4d0e89a7f9daee59fe73774999aa778e83fe84e3cd618772bbc8bb1`.
- `tests/test_stage_a_authorized_experiment.py` — git blob **0531c777303e330b6c6959b74cbffbad00036757** matching the pre-run tests.
- `docs/research/results/stage_a_2026_11_09_raw.json` — git blob **df16c1071fdc6b82067b9462532a02005614a145**, matching local SHA-256 `397a109340315bdfe07a7eeec0a8b7329c417ff2c78cae8cfdaf30db5f5e2685`.
- `docs/research/results/stage_a_2026_11_09_train.log` — git blob **c116f1dd2e95e1ff2402ca87a6e20bda9a83d0ba**, matching the original local console log exactly.

After training, the same local mounted research workspace ran **59/59 tests PASS** again (Python 3.13.5 / torch 2.10.0+cpu); this does not claim a full original repository or GitHub Actions test pass. A zipped snapshot of the mounted research modules, unit tests, exact result JSON, per-checkpoint CSV, logs and preregistration is provided as a conversation artifact. No private terminal-test confirmation exists. GitHub Actions remains manual-only due to exhausted credits. **The research PR stays draft and unmerged.**

**Correction to the earlier provisional provenance note:** The original runner and full raw results have now been committed byte-for-byte, so the GitHub research branch is no longer missing those two artifacts. The mounted workspace still is not a complete clone of the original Foundation repository.
