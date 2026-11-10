# Mentra V46 — integrity-only preflight status (2026-11-10)

**Status:** CODE_AND_PROTOCOL_COMMITTED; SOURCE_BLOBS_VERIFIED; SYNTHETIC_PREFLIGHT_PASS; REAL_NATIVE_INTEGRATION_NOT_RUN; FRESH_NOT_STARTED. Continue on draft/unmerged PR #26. Nothing here revises V0.45–V45 results or frozen Foundation gates.

## Exact GitHub source locks

- `docs/research/NATIVE_VERIFIER_FEEDBACK_V46_PREREG_2026-11-10.md`: `b445532b01f043320279722e26c273bf5c7ddb22`
- `mentra/native_verifier_feedback_v46.py`: `c5b718c71f11665702692fc444f6be980ea2c41d`
- `tests/test_native_verifier_feedback_v46.py`: `286a57db00019ba0d2348fa2b42f5fd893f11192`
- `.github/workflows/mentra-v46-feedback-preflight.yml`: `0cae28f2c2614098699f5efc6e5f19c9f9b30953`

All four blob hashes were read back and matched the exact local source/protocol/workflow bytes, including their final newlines. Frozen `mentra/model.py` = `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`, `mentra/native_lora_factors.py` = `c925c7f6c1eaaf6111822c2f9332a5f117693fab`, Foundation threshold = `9e29c876ec584a629da3aa2fc056b532be0d47bf`.

## Local CPU preflight, **not a native run**

Command: `python -m unittest discover -s tests -p test_native_verifier_feedback_v46.py -v`.

Result: **11 tests, 11 passed** on Python 3.13.5 with PyTorch available. These were executed in a partial local workspace using faithful but *minimal stand-ins* for `Sentence` and `toggle_involution` because the complete GitHub source tree was not locally mounted. Only fixed-label generation, leakage checks, split checks, scrambled negative controls, feedback differentiability, malformed-input refusal and deterministic behavior are demonstrated. No claim that repository-level tests or native `MentraLM` end-to-end smoke passed.

Preflight-only development seeds:
- 64701: 256 train rows, 32 heldout-state test rows, 20 supported token IDs, 0 verifier-only unsupported IDs, 128 intervention triplets/action.
- 64702: 256 train rows, 32 heldout-state test rows, 20 supported token IDs, 0 verifier-only unsupported IDs, 128 intervention triplets/action.
- 64703: 256 train rows, 36 heldout-state test rows, 20 supported token IDs, 0 verifier-only unsupported IDs, 128 intervention triplets/action.

These checks use no optimizer, do not access target law labels and do not inspect fresh seeds 64801–64805.

## GitHub Actions infrastructure result

Workflow: `Mentra V46 verifier feedback preflight (no fresh seeds)`, [run 42834604881](https://github.com/Orchard254/Mentra-Ai/actions/runs/42834604881), triggered on branch commit `4c6b2f61358f2a4bd1f5007457392d43fee5c22a`.

GitHub returned **completed/failure** on 2026-11-10 at 14:29:35 UTC, about three seconds after creation. The job showed **no steps**, `runner_id=0`, empty `runner_name`, and no decoded job logs (log endpoint returned 404 BlobNotFound). Accordingly **no actual test command is known to have executed**. Cause remains **unknown**; cannot attribute this to code, Python, dependencies, quota or permissions without runner/check-run diagnostics. Do not mark real native integration PASS or FAIL based on this status.

## Safe continuation gate

1. Diagnose whether Actions runner provisioning is available and get check-run diagnostics (do not guess).
2. Run exact focused tests against real project imports and native two-step DEVELOPMENT seed smoke on an available CPU machine; if a test fails, amend the code/protocol, record changes, and lock new Git blobs before fresh.
3. Only after passing the native integration gate and prospectively rechecking all immutable source blobs should fresh V46 seeds 64801–64805 be run once. Report all six arms, all 180 stage records, full coverage denominator, extra teacher queries, negative control, old-task hash invariance, and non-affine refusal.

**No V46 trained-model result or transfer improvement is claimed.** Keep PR #26 draft/unmerged.
