# V46 source-checkpoint factor accessibility — exact-source development diagnostic (2026-11-11)

**Status: bounded positive diagnostic about representation accessibility. NOT historical V46 reproduction, not an autonomous concept-learning claim, not evidence of pretraining cost advantage.** PR #26 remains draft and unmerged.

## Question

Why does the original V46 pretrained factor reader struggle when scratch learning succeeds, and why does source-training MKLDNN change downstream coverage on seed `64703`? In particular, does 200-step source training erase factor information from the native Transformer, or make the information harder to extract through pooled representations?

## Reproducibility boundary

- Exact **10 native source dependencies** byte-verified by their Git blob SHA-1 (the same locked dependency set as `scripts/diagnose_v46_mkldnn_phases.py`). The original modules and V46/V47 training algorithms were not modified.
- **Only existing V46 development seed `64703`**. All V46 fresh/protected seeds `64801–64805` and other sealed cohorts were untouched; the script refuses even `64701` and `64702` to avoid post-hoc expansion.
- Local environment: **Python 3.13.5, PyTorch 2.10.0+cpu**, two CPU threads. Historical V46 report was made with **Python 3.12.14, PyTorch 2.15.0+cpu**, which remains unavailable locally.
- Source training uses the unchanged V39 native `RoutedMentra`, `AdamW` at learning rate 0.012, same native/route optimizer parameter ordering and minibatch seed, original `200 × 32` supervised source presentations. Only the source-training MKLDNN switch differs. Both conditions start from **identical model weights**.
- Freeze and inspect snapshots at optimizer steps **0, 20, 80, 200**. Actual V46 factor training is **not** changed or rerun in this study. The separate preceding phase-isolation study had already shown MKLDNN-source ON → 264 correct /384 answered/640 possible and OFF → 128/128/640 on the same seed.
- The read-only **ridge probes use true factor labels from the 256 source-training sentences** to diagnose accessibility. Those targets do not train the native network, V46 factor learner, or V47 repair. The probes are intentionally privileged diagnostics, and their accuracies are **not operational factor accuracy**. The test uses 128 actor/patient-disjoint sentences. Ridge penalty λ=1, fixed without tuning on test results, mean/scale estimated only from diagnostic train rows, intercept unpenalized. Factor sign is evaluated with training-determined orientation, not optimized on test answers.
- Feature layers: token+position embeddings, Transformer block output, final layer normalization. Readouts: uniform mean of seven tokens, one known factor position `(1,3,5,6)` per channel, and flattened seven-token features. The localized readout is explicitly privileged; it is diagnostic evidence of representational accessibility, **not** generalization to unknown token structure.

## Key result — information remains accessible locally

**Current source training with MKLDNN enabled:**

| Source SGD steps | Original source test | Final-normalized pooled factor scores (voice, verb, negation, tense; /128 each) | Final-normalized localized scores | Final-normalized all-token scores |
|---|---:|---|---|---|
| 0 | 54/128 | 128, 128, 128, 128 | 128, 128, 128, 128 | 128, 128, 128, 128 |
| 20 | 87/128 | 128, 125, 128, 128 | 128, 128, 128, 128 | 128, 128, 128, 128 |
| 80 | 128/128 | 128, 68, 91, 77 | 128, 128, 128, 128 | 128, 128, 128, 128 |
| 200 | 128/128 | **128, 67, 86, 74** | **128, 128, 128, 128** | **128, 128, 128, 128** |

**MKLDNN disabled in source training:** The same final pooled results **128, 67, 86, 74** and **128/128 ×4** for localized and all-token probes. At step 80, pooled was **128, 68, 91, 76** instead of 128,68,91,77. Both source models achieve 96/96 validation and 128/128 test at the final checkpoint.

This establishes a specific access effect in this benchmark: **simple mean pooling loses easy linear separability of three factors during source training, while factor information remains linearly readable from individual or concatenated native token states**. The result does not establish a permanently lost representation, true natural-language semantics, or a universal reason every pretrained factor head might fail. The diagnostic layer probes use direct factor labels; the authentic V46 factor learner never receives them.

## Quantifying source numerical divergence

| Source step | Relative L2 weight difference (ON vs OFF) | Maximum absolute hidden-state difference on 128 heldout sentences |
|---|---:|---:|
| 0 | 0 | 0.000000536 |
| 20 | 0.001478 | 0.007963 |
| 80 | 0.004200 | 0.035002 |
| 200 | **0.003325** | **0.026877** |

The initial trainable weights and source-task results are identical. Their hash fingerprints diverge after the first optimizer updates. At source step 200, trained model parameter L2 distance is approximately **0.33% relative**; the maximum absolute difference in final-normalized token states is approximately **0.0269**. The source network reaches the same old-task performance on both backends, yet the prior unchanged V46 decoder had different downstream inference coverage. **The pathway from particular numerical differences to each downstream factor error is not fully causally localized.** No assertion that MKLDNN caused the historical PyTorch-version mismatch is supported.

## Checks and limitations

Seven new tests cover: development-only seed guard, forbidden protected-seed rejection, valid feature extraction shapes, invalid ridge shapes, nonmutating read-only ridge behavior, manipulated source-checkpoint failures, and direct read-only probing without changing pretrained weights. The combined local suite reports **76/76 PASS**. The script verifies the 10 exact locked Git blobs *before* executing training and saves all 2 ×4 ×3 ×3 ×4 factor-probe outcomes in a JSON file. Baseline source parameter hashes at step 200 were compared with the previous independent phase-isolation run and matched **exactly for both MKLDNN choices**.

The experiment's single seed and privileged diagnostic labels mean it is useful for mechanism localization, but not for sweeping effectiveness or independent replication. Synthetic fixed positions and teacher-supplied action identities remain significant simplifications. No sealed seed was run. No source training/update gradients from diagnostic ridge labels were allowed.

**Next gate:** Historical Python/PyTorch pinned-environment rerun for 64701–64703, plus representation/content-generalization ablations and an equal-cost comparison against scratch **only after the historical mismatch is documented or resolved**. Do not quietly replace the original historical result or advance PR #26 out of draft.

## Reproduction

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest tests.test_v46_source_checkpoint_readability -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.diagnose_v46_source_checkpoint_readability \
  --seed 64703 --output artifacts/v46_source_checkpoint_readability_64703.json
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -v
```

Machine-readable results: `docs/research/V46_SOURCE_CHECKPOINT_READABILITY_RESULTS_2026-11-11.json`. Historic mismatch and phase-isolation details remain separately documented in `V47_HASH_VERIFIED_NATIVE_DEVELOPMENT_2026-11-11.md` and `V46_NUMERICAL_BACKEND_PHASE_SENSITIVITY_DEV_2026-11-11.md`.
