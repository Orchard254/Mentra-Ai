# V47 authentic-source verification gate — status on 2026-11-11

**Gate is committed and fail-closed; authentic neural training is NOT verified.**

- Research PR: https://github.com/Orchard254/Mentra-Ai/pull/26
- Triggering workflow commit: `3d775722737bd197994b9c9478f9ea3c8e86a4ee`
- Workflow: `.github/workflows/mentra-v47-exact-dev.yml`
- GitHub Actions run: https://github.com/Orchard254/Mentra-Ai/actions/runs/42961640378
- Status: `completed / failure`, created `2026-11-11T04:48:42Z`, updated `2026-11-11T04:48:46Z`.
- GitHub reports one `exact-native-dev` job, `failure`, **zero listed steps**, zero artifacts.
- GitHub job-log endpoint returned HTTP 404 `BlobNotFound`. **Actual root cause is unknown.** No training log or authentic integration-test result exists from this run. The roughly four-second start-to-completion interval is compatible with a pre-step issue but is not proof of any particular cause.

## What actually passed

Local/source-derived environment (not an exact checkout):

- Existing V47: 29 passed tests, 9 exact-repository integration tests skipped.
- New exact-checkout gate: 4 passed tests, including injected historical V46 discrepancy, injected incomplete V47 repair, a clean control, and protected-seed restrictions.
- Combined: `Ran 42 tests ... OK (skipped=9)`, i.e. **33 passed and 9 skipped**. Never count skipped native tests as passes.
- The gate Python files and YAML were compiled/parsed locally; all three committed file Git blob SHA-1 values exactly matched the tested local copies.

## What the exact-repository workflow would test if it can run

1. Check SHA-1 Git blob identities for **eight authentic native source files**, including the original model, V46 sources and V47 repair.
2. Run the 4 fail-closed gate tests.
3. Run all 9 native V46 integration tests and **fail if any is skipped**.
4. Reproduce original V46 **pretrained+feedback** and **scratch+feedback**, and run all four V47 arms on seeds `64701, 64702, 64703` only.
5. Persist separate per-seed records for original V46 and V47; require historical source 0/0 coverage/correct and scratch 1920/1920, and require V47 1920/1920 complete chains. Any mismatch is a failing result, not silently rewritten evidence.
6. Preserve logs and all partial development output as GitHub Actions artifacts on success or step-level failure.

**The V47 source-derived mirror does not replace any of these authentic executions.**

## Manual exact-checkout fallback (if GitHub runner remains blocked)

On a true checkout of this branch, with CPU PyTorch installed and Python 3.11:

```bash
python -m unittest discover -s tests -p test_v47_exact_checkout_gate.py -v
python -m unittest discover -s tests -p test_native_factor_recovery_integration_v47.py -v
python -m scripts.v47_exact_checkout_gate --output-dir artifacts/v47_exact_dev
```

Do not run against manually recreated `mentra/model.py` or substitute pretraining modules. If the native integration tests skip, treat the result as **not run**. Check the eight Git blob hashes listed in the workflow first. No fresh/sealed seeds may be used before the development gate is resolved. Neither source accuracy nor joint continual learning/efficiency is established by a failing CI run.
