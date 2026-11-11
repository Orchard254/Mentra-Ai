# V47 exact-checkout gate hardening — development integrity review

**Date:** 2026-11-11. **Scope:** PR #26, research/concept-formation-v1-2026-11-09. **Result:** FIVE gate design gaps corrected, with failing controls. **Native repair remains UNVERIFIED on the exact repository.** No protected seeds used. This is infrastructure work, not a new neural-learning success.

## Confirmed gaps and changes

1. **Baseline mismatch previously ignored.** The exact gate now pairs `V46 source_feedback` ↔ `V47 pretrained_baseline` and `V46 scratch_feedback` ↔ `V47 scratch_baseline` for **each** historical development seed. It requires equality of `complete_chain`, `new_correct`, `new_covered`, `possible_new`, and the **entire six-task stage record**, including coefficients, coverage, correctness and abstentions. It also verifies equal original source validation and test counts. Per-seed comparisons and failures are persisted before the final hard gate. Injected score, coverage and equal-total stage-coefficient mismatches must all fail.
2. **Incomplete factor recovery could pass.** The gate now separately requires **every one of four factor channels** to score **128/128 up to independent sign** and `joint_full_state=true` on **each of three** development seeds. It additionally requires each of the pretrained-repaired and scratch-repaired six-task chains to pass, with 640/640 downstream predictions for each seed and six stage records. Missing audits, 127/128 factor recoveries, and a failed scratch chain trigger independent hard failures. *Up-to-sign* is diagnostic only; no signs are chosen from heldout truths in the learner.
3. **0 discovered tests could report green.** A dedicated Python `unittest` runner now checks the complete nine-test **identity set** plus `testsRun==9`, no skips, failures, errors or expected failures. It emits a success sentinel only after all conditions pass. Zero/fewer/disguised tests, skipped tests, failed tests and erroring tests have negative controls. Workflow uses this runner instead of grep-only skip detection. Local mirror with absent authentic V46 dependencies must and does fail this native runner with `EXACT_NATIVE_TESTS_SKIPPED: 9`.
4. **Heldout audit used unrelated test-row identities.** The authentic integration test now calls a read-only graph-source provenance audit over every actual **training source** transition, the exact action-transformed row and restored row, and both source rows of every verifier pair, together with the inferred anchor tokens. It demands source origin, exact transformation, allowed/heldout state membership and no anchor outside the observed source/transform vertices. Tests inject a forbidden transformed factor state, a forged transformed token and an unsupported graph anchor; all are rejected. State identities are used only for audit, never to fit the graph or factor reader.
5. **Dependencies did not trigger CI.** Workflow push-path filters now include the authentic Transformer, relational chain, native factor loss, LoRA, sidecar, V46 feedback, `factor_transfer.py`, both V47 modules, both exact-gate scripts, and all relevant test suites. The factor-transfer dependency is also pinned by a Git blob check; pre-existing original-native hashes remain locked. Changes to a locked dependency deliberately fail the old hash gate until the lock is intentionally reviewed.

## Local execution evidence

Commands (in the V47 source-derived development environment, using PyTorch 2.10.0+cpu):

```sh
PYTHONPATH=. python -m py_compile scripts/v47_exact_checkout_gate.py scripts/v47_native_test_runner.py tests/test_v47_exact_checkout_gate.py tests/test_v47_native_test_runner.py tests/test_native_factor_recovery_integration_v47.py
PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
# 62 tests, OK (skipped=9) — 53 local passes, NINE authentic native tests NOT executed.
PYTHONPATH=. python -m scripts.v47_native_test_runner
# Correctly fails locally: EXACT_NATIVE_TESTS_SKIPPED: 9 (no false positive).
```

**Do not treat 53 local passing tests as an authentic native integration pass.** This environment has reconstructed/mirror legacy components, not an exact GitHub checkout. The nine tests remain skipped here, and the exact V46 historical coverage discrepancy remains unresolved. The original V47 candidate scientific claim is unchanged.

## Authentic-checkout execution gate

In a full checkout of the exact PR branch, verify the source hashes then run:

```sh
python -m unittest discover -s tests -p test_v47_exact_checkout_gate.py -v
python -m unittest discover -s tests -p test_v47_native_test_runner.py -v
python -m scripts.v47_native_test_runner
python -m scripts.v47_exact_checkout_gate --output-dir artifacts/v47_exact_dev
```

Both runners must succeed; inspect the stage-by-stage per-seed records and the gate summary. `matches_historical_v46`, `v46_v47_baseline_equivalent`, `v47_pretrained_four_factors_all_seeds`, `v47_scratch_four_factors_all_seeds`, `v47_full_recovery`, and `v47_scratch_recovery` must **all be true**. Protect sealed seeds `64801–64805` from any training run.

Earlier GitHub Actions [run 42961640378](https://github.com/Orchard254/Mentra-Ai/actions/runs/42961640378) failed before any recorded step, with no log available (`BlobNotFound`). Root cause **unknown**. A new workflow trigger is not itself evidence of successful execution. Report any subsequent job status separately.

## Limitations

Even if this strengthened gate passes, V47 factor accuracy is computed *up to sign*, the affine downstream family and intervention factor identities are supplied, the original native source is frozen, and scratch V47 matched the candidate repair in the source-derived local experiment. Native success does not demonstrate cheaper shared-weight continual learning. No general-intelligence claim.
