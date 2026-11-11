# Mentra V57 — shared-weight zero-rehearsal negative result (2026-11-12)

**Status:** exploratory DEVELOPMENT ONLY, real local CPU PyTorch training; **NOT** the native V46/V47/V56 repository Transformer and **NOT** a continual-learning breakthrough. GitHub Actions was not used because account credit is exhausted. PR #30 remains unchanged and unmerged. Protected Mentra seeds 64801–64805 were never accessed.

## Question

Can ordinary shared-trunk gradient updates acquire five later rule skills while retaining the old source skill, **without replay of any earlier task's data**? Compare an unregularized trunk, EWC diagonal-Fisher consolidation, frozen trunk, and stored output-Jacobian projection against a six-model structural-isolation control. Unlike V52–V55, this is a *neural weight update* experiment rather than a verifier-graph study.

## Toy setting and exact boundary

- Fixed synthetic observation mechanism: eight binary bits mixed through a deterministic seed-specific random `8×20` projection, tanh and Gaussian observation noise. Four bits are privileged true factors for teacher-supplied task labels; four are nuisance. This is not a language task, learned rule identity, or open-world semantics.
- One **source** skill: predict all four latent bits using four binary outputs. Then sequentially learn five new skills: XOR(0,1), XOR(1,2), XOR(2,3), majority(0,1,2), XOR(0,2,3). Parity and threshold/majority are the two preselected toy rule families. Task IDs and supervision are supplied, not discovered.
- Same initialized shared trunk per seed for all arms: `20→40 tanh→24 tanh`, source head `24→4`, and five `24→1` new task heads; 2,049 total neural parameters (1,824 shared trunk).
- Source `160×128` training minibatches; five new tasks `120×128` each, AdamW LR 0.009, weight decay 0, no early stopping, two CPU Torch threads. Total 760 optimizer steps per arm. Old task heads remain fixed; EWC and projection store summaries **only at the end of the current task**, not old examples.
- Development seeds `91031, 91032, 91033` are repeatedly observed and are **not independent prospective confirmation**. The gradient-projection method was added after observing the first pilot and then rerun on the same three seeds. A final batch of 512 independently sampled noisy observations per seed is used for read-only audit. Neither test labels nor past training examples enter later task updates.
- Independent control retains **six full separate networks** (old source model + one per new skill). This prevents forgetting by isolation, but is explicitly **not shared-weight lifelong learning**.

## Measured result, three development seeds, Python 3.13.5 / torch 2.10.0+cpu

| Method | Mean final six-task bit accuracy | Mean final source accuracy | Full six tasks >=98% per task | Total binary teacher bits / seed | Retained parameter or summary floats / seed |
|---|---:|---:|---:|---:|---:|
| Shared naïve fine-tuning | **72.47%** | **68.78%** | **0/3** | 158,720 | 2,049 |
| EWC regularization (λ=0.08; normalized diagonal) | **73.14%** | **80.39%** | **0/3** | **163,328** | **23,937** |
| Frozen shared trunk, train new heads | **76.45%** | **99.95%** | **0/3** | 158,720 | 2,049 |
| Projected step against stored task-output Jacobians | **75.35%** | **69.84%** | **0/3** | 158,720 | **330,369** |
| Separate full model for each task | **99.65%** | **99.95%** | **3/3** | 158,720 | **12,294** |

Each method consumes **760 training optimizer steps per seed**; none demonstrates progressively decreasing new-skill label needs or updates. The separate-model control uses six times the neural model parameters but **much less stored-float memory than the tested gradient-projection method**. These floats are not measured end-to-end peak memory: optimizer state, runtime activations and all data-pipeline buffers are omitted. EWC charges an additional 4,608 labeled output bits for source/current-task Fisher construction, projection stores 144 unlabeled current-task inputs' output Jacobians.

**When each task was first learned**, the naïve, EWC, and projection arms usually reached at least 99% on that task. After later shared-weight updates, final XOR accuracies collapsed toward 50–66%; the result therefore isolates genuine forgetting rather than only a failure to fit new labels. In the frozen arm the source stayed intact, but the fixed representation never mastered several XOR skills. Negative controls are decisive under **these exact artificial conditions**, not a universal impossibility theorem.

## Verified failure/retention gates

Eight local Python unit tests PASS: reject protected/unregistered seeds, separate training/test generators, check parity vs nonparity rule definitions, dynamically intercept current-task targets to rule out old-target calls during a new-task update, confirm shared trunk **really changes** while old head remains fixed, verify frozen trunk is unchanged, confirm EWC Fisher uses only current-task data and charges its extra bits, confirm projection summary does not consume teacher labels, and check model-memory accounting.

Local source hash (Git blob SHA-1): `3037fc6bb122d157a63f64ca47e0531bb06c8fbf`. Local test hash (Git blob SHA-1): `7dd2b84f8e5e34b6e00462931211ad39c6883740`. Both fetched back from GitHub and matched exactly.

## Reproduce without GitHub Actions

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -p 'test_v57_shared_plasticity_dev.py' -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_v57_shared_plasticity_dev \
  --seeds 91031 91032 91033 --output artifacts/v57_shared_plasticity_dev.json
```

Full per-seed/per-task trajectories, supervision, time, parameter and auxiliary-summary costs are retained in a locally generated evidence ZIP with SHA-256 manifest; this report summarizes measured values. The three dev seeds are not sealed samples.

## Interpretation / decision

- **Shared-weight zero-rehearsal learning remains unsolved.** EWC and the projected optimizer did not reliably protect old skills in this toy distribution. Source representations retain old content only if trunk weights are frozen; the frozen trunk then lacks usable XOR features.
- **Separate models are a powerful control.** Their retention is architectural rather than shared-weight, and they require six independently stored networks.
- **This is not proof that EWC/OGD universally fails.** The tested penalties, small models, update counts, and nonlinear task sequence are particular choices; the projected variant was selected after dev inspection.
- **No decreasing marginal cost** can be inferred because the script fixes 120 steps and 15,360 new-task labels for every new skill.
- The original source has different dimensions/task grammar from Mentra's locked V46/V47/V56. No native V56 result is fabricated; a partially assembled local copy failed exact SHA validation, and training must remain fail-closed until all exact dependencies are verified.

**Next useful branch gate:** a locked, harder *continual* experiment with explicit data/label/compute budgets, source representation accessibility probes, useful parameter sharing versus independent networks including memory, and real regression retention gates. Do not merge V57 or unlock protected V46 seeds based on this negative result.
