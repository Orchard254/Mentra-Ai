# Mentra developer guide — active development entry point

**Scope:** A clean starting point for coding on the owner's independently trained AI model. This does not change the scientific protocols or promote an unqualified checkpoint.

## 1. What to build on

| Area | Active entry point | Purpose |
|---|---|---|
| Native architecture | `mentra/model.py`, `mentra/tokenizer.py` | Project-controlled causal Transformer and UTF-8 byte tokenizer |
| Standalone training/inference | `mentra/train.py`, `mentra/generate.py` | New weights from initialization and checkpoint-based text generation |
| Continual learning (experimental) | `mentra/continual.py` | Replay-free modular neural skill training and strict source provenance |
| Controlled teaching pilot | `scripts/colab_arithmetic_pilot.py`, `notebooks/Mentra_Colab_Native_Training.ipynb` | Fixed versus diagnostic lesson selection using true neural updates |
| Model tests | `tests/` | Unit, regression and deliberately limited research checks |
| Research archive | `benchmarks/`, root `RESULTS_V*.md`, `BENCHMARK_V*.json`, `mentra/*_v*.py` | Historical protocols and evidence: **do not bulk move, delete or rerun** |
| Milestone / vision | `docs/PRODUCT_VISION.md`, `PROJECT_STATUS.md`, `docs/ADAPTIVE_CURRICULUM_STRATEGY.md` | Product goal, measured status, training hypotheses |
| Weight restoration | `ARTIFACT_HANDOFF.md`, `WORKFLOW.md` | External checkpoint provenance and incremental report packaging |

The repository currently contains many historical research files. They are **intentionally preserved** to protect old evidence and reproducibility. This guide selects the maintained paths; it does not claim a risky wholesale reorganization has already happened.

## 2. One-time setup (Windows, Linux, Colab)

Use Python 3.10+ with a supported PyTorch installation. On Windows, run these commands in PowerShell from the cloned repository root; on Linux or Colab, run them in a terminal or notebook shell.

```bash
python -m venv .venv
# Activate the virtual environment for your OS, then:
python -m pip install -r requirements.txt
python -m mentra.devcheck --report output/developer-preflight.json
```

`mentra.devcheck` does **not** download external models, access the network, train for multiple steps, load arbitrary checkpoint binaries, or spend cloud GPU credits. It verifies required source files, PyTorch availability, the Colab notebook format and an in-memory real forward/backward/optimizer update of Mentra's own native model. Its report includes source SHA-256 hashes. It considers absent historical weights **a warning, not a blocker** for fresh scratch training.

The original `MentraLM` is small enough for CPU developer smoke tests. GPU availability in Colab is variable; nothing here enables a paid instance.

## 3. Checks before a code change

```bash
python -m pytest -q tests/test_model.py tests/test_devcheck.py
python -m pytest -q tests/test_colab_arithmetic_pilot.py
python -m pytest -q tests/test_continual.py tests/test_continual_readout.py tests/test_causal_skill_attention.py tests/test_strict_disjoint_provenance.py
```

These are progressively more expensive. Run the **full** suite (`python -m pytest -q`) before merging code that changes shared model behavior, when time/dependencies allow. A passed environment preflight is **not** equivalent to a passed model benchmark, nor does a failing GitHub Actions run automatically mean source tests failed: inspect actual executed steps and logs.

For a minimal from-scratch train/infer wiring check (generates weights but does **not** prove competence):

```bash
python -m mentra.train --preset micro --steps 20 --device cpu --output checkpoints/developer-smoke.pt
python -m mentra.generate --checkpoint checkpoints/developer-smoke.pt --prompt "The farmer" --tokens 24
```

For the independently controlled teaching diagnostic, follow [Colab instructions](COLAB_START.md). Do not spend more GPU time merely to improve train loss without qualifying untouched generalization tests.

## 4. Branch, review and artifact discipline

- Branch from current `main`; develop one coherent implementation per PR and run relevant tests **before** integration. Do not merge 100-file old research branches into the product core to make them disappear.
- Keep work in `mentra/` (native runtime), `scripts/` (training/benchmark entry points), `tests/` (regressions), `docs/` (living guides), `notebooks/` (Colab). Avoid adding another versioned root-level research file for every attempt.
- Do **not** overwrite old checkpoint/report names or protected final evaluations. New runs go into `output/`, `runs/`, `reports/`, `checkpoints/`, or `artifacts/` — all ignored by Git. Source and concise **non-sensitive** findings may be committed.
- Never commit `.env`, tokens, teacher credentials, licensed private training corpora or personal user data. Verify a model/data license before using generated external teacher outputs.
- A fresh clone **does not include** official V0.3/research binary weights. To exactly resume an old lineage, restore the trusted separately held archive and verify its SHA-256 against `ARTIFACT_HANDOFF.md`; file presence alone is not proof. Do not treat the newly generated smoke checkpoint as historical V0.3.
- Preserve architecture baselines and matched scratch controls. Report both passing and failing seeds, all-in teacher/student compute and previously unexposed test splits before making learning-efficiency claims.

## 5. What is still not ready

1. **General-purpose model quality:** The small controlled-grammar student is not a validated general-purpose assistant; the Colab arithmetic pilot originally scored 0/7 in each arm at 80 updates.
2. **Official weights in GitHub:** Not available. Independent restoration must be verified before claiming reproducibility of historical model weights.
3. **Reproducible GPU pipeline:** Colab notebook exists; cloud execution has **not** been independently demonstrated by this guide. Long-run resume, storage durability and cost tracking need follow-up work.
4. **Automated GitHub Actions:** Historical jobs have been blocked by missing runners / account availability; use actual local execution evidence, not the apparent status of queued or aborted workflow jobs.
5. **Data efficiency:** Adaptive teaching, deep reasoning and reusable conceptual understanding are still hypotheses. Use strict leakage checks, fresh generalization tests and equal-cost controls.

**Implementation priorities:** (a) stable/checkpoint-resumable source training with validation and model cards; (b) broader licensed text data and competence benchmarks; (c) verifiable teacher-generated lessons and diagnostic curriculum; (d) carefully controlled continual reuse; (e) scale hardware only after measured gains. No architecture replacement or new model release is implied by repository housekeeping.
