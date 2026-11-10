# Mentra V38 pre-fresh amendment a1 — original native model parity correction

**2026-11-10, committed BEFORE any reserved 58201–58205 run.** Append-only integrity note to `NATIVE_LEXICAL_TRANSFER_V38_PREREG_2026-11-10.md`; do not overwrite its original record or redefine gates, seeds, architecture, optimizers, step budgets or source-code branches. V38 remains draft/unmerged.

## Discovered pre-fresh discrepancy

An initial developmental run used an isolated local class structurally equivalent to the repo's `MentraLM` but compressed into shorter source lines. A subtle implementation/initialization difference changed the stochastic learning trajectories. That first developmental readout (frozen 380/384, plastic 384/384 with old loss 179, scratch 384/384, zero-shot 185/384) **must not** be used as the final exact-source developmental baseline. It is preserved in the prereg history solely as an audit trail. It was **development only** and no fresh seed was run.

To remove the ambiguity, local `mentra/model.py` was replaced by the exact original repository source. **Git blob SHA-1 `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` matched GitHub.** The newly added V38 experiment and test files also matched their remotely fetched Git blobs:
- `mentra/native_lexical_transfer.py`: `2f9ad0980ed656f4ada1b3b92d1b150523a634fe`
- `tests/test_native_lexical_transfer.py`: `1099cb64a0736bc204620613be64bec76967425e`

All **11/11** focused tests re-passed with the exact source `MentraLM`, and the three development seeds were rerun from scratch with the same registered configurations (240 old pretrain + 240 new steps). No fresh seed had been inspected.

## Corrected exact-model developmental measurements

| Arm | New heldout correct /384 | Old heldout net delta /384 | First two >=95% validation checkpoints (seeds 58101,58102,58103) |
|---|---:|---:|---|
| frozen_new_rows | **384/384** | **0** | 40,60,40 |
| plastic_no_replay | **384/384** | **-86** | 40,40,40 |
| scratch | **384/384** | N/A | 60,80,60 |
| zero_shot | **194/384** | **0** | none |

Old source heldout: **128/128 for every developmental seed**. Frozen transfer and scratch now both finish perfectly; frozen reached the validation mastery criterion earlier on all **3/3 DEVELOPMENT** seeds, but this result is not fresh-seed evidence or a claim of general transfer.

- Exact original model local Git blob: `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`.
- Full corrected development JSON SHA-256: `602e9a2112577af20a7dea83eced01542bbfbf5491b2b1d0c77259e29bb7f621`.
- Experiment source SHA-256: `eb6d35a13d957938e8ecf40164fa721561947e823f96153744c3c2d53edd0a47`.
- Focused tests SHA-256: `de7b595aee42f33ba0d722fe2a0f80f7188e051374eb4d33eefb0abe72f1bec4`.
- Runtime: Python 3.13.5, PyTorch 2.10.0+cpu, 2 PyTorch CPU threads.

**Gates unchanged** from preregistration. No original-repository CI pass is claimed. This a1 exists precisely to prevent the first exploratory local-copy deviation from contaminating the fresh V38 claim.
