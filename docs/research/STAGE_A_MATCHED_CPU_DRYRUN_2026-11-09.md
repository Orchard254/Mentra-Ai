# V2 matched-data CPU dry run — 2026-11-09

**Status: PASS (data-only rehearsal); not trained, not Foundation certified.**
Scope: exploratory research branch only, separate from frozen Foundation V1. GitHub Actions is intentionally manual-only because account credits are exhausted.

## What was actually executed

A local isolated workspace containing GitHub-blob-matched Mentra research files used Python 3.13.5 and CPU-only PyTorch 2.10.0. The command `bash scripts/run_relation_study_cpu_preflight.sh` completed with **exit 0** and ran the nine allowlisted source/unit suites: **55/55 tests PASS**, including the new four paired-batch tests. It then emitted the separate Stage A proposal receipt showing **0 optimizer steps executed** and `training_authorized:false`. This was **not a full original Git checkout or Foundation unit-test suite**.

For the read-only full-epoch audit, `python -m mentra.relation_study_v2_dryrun`, using seed 5201 and epoch 0, every proposed train batch was materialized through `canonical_train_case` and `make_inference_batch` and matched to the static balanced corruption control:

| Check | Observation |
| --- | ---: |
| Source/negative shared model-input tensors | Exactly the same two tensors by construction |
| Proposed fixed-width batches | 162, each 64 examples |
| Distinct training case keys | 10,368/10,368 |
| Three-demo vs six-demo presentations | 5,184 / 5,184 |
| Exact 12-class histograms in 8 layout/count strata | Equal (108 observations per class/stratum) |
| Real query targets differing from corrupted targets | 9,482/10,368 |
| Real query targets coinciding with corrupted targets | 886/10,368 |
| Neural model forward calls | 0 |
| Gradient/optimizer steps | 0 |
| Public reserved/terminal rows touched | 0 |

Source and control proposed arms share **the same case order and demonstration/query inputs**. Their only difference in this rehearsal is the target vector. All input tensors are produced from canonical training records; the neural model would receive only `(demonstrations, queries)`, with labels kept separately. No neural loss, accuracy, gradient, or trained representation was evaluated.

### Reproducibility digests

For seed 5201, epoch 0, local execution produced:

- Input tensors SHA-256: `c1a136fa0d500d3608096a15cdf389cb0e5c3c4217a6077319a75b56f25d25c7`
- Ordered case keys SHA-256: `6419f36f36257baa0c7bd8f4d114b6886fd94b81e13cf2c9e5fe24f6bef9e1f4`
- Exact Git blob SHA-1 for `mentra/relation_study_v2_dryrun.py`: `14ba46313932b6b4ff01bb00bb599252e4e0661d`
- Exact Git blob SHA-1 for `tests/test_relation_study_v2_dryrun.py`: `b3b86842e4461bcc8c9bf6c6c1b012e4f426fde4`
- Exact Git blob SHA-1 for `scripts/run_relation_study_cpu_preflight.sh`: `bb5442687558618eacedea4fbe86fbd8d8719965`

These source/blob checks ensure the newly committed research files match the locally verified bytes. The full original repository suite remains unverified without a checkout; do not claim otherwise.

## Scientific interpretation and remaining block

**This passes paired *data provenance*, not paired neural experimental validity.** The student has not learned a relationship in this round. A future training protocol must still specify the exact optimizer and learning-rate schedule, training-seed initialization, independent meaningful unrelated-task pretraining control, actual per-step provenance checks at optimizer boundaries, model/optimizer/checkpoint artifact hashes and full cumulative costs. The first-stage zero-shot rule transfer result must be reported separately from any later zero-rehearsal continual-learning retention chain. The public reserved set is not cryptographically sealed; a genuinely private external terminal test remains necessary.

The `start_training` and `require_training_authorization` gates remain closed, and the frozen Foundation V1 threshold file and prior adjudications have not been altered. No owner approval is inferred from continuing research.
