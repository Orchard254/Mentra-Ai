# Mentra V46 — local native integration gate (2026-11-10)

**Current status:** Launcher source committed and exact bytes read back. Only its syntax, Git blob hashing, and fail-closed reporting behavior have been tested locally in this conversation. **It has NOT yet been executed against a complete checked-out Mentra repository.** Therefore: `REAL_NATIVE_INTEGRATION_UNVERIFIED`, `V46_DEVELOPMENT_NOT_RUN`, `FRESH_NOT_STARTED`.

## Why this path

GitHub Actions run [42834604881](https://github.com/Orchard254/Mentra-Ai/actions/runs/42834604881) ended in failure before a runner or steps were allocated. Neither a Python test nor a model failure is evidenced by that run; check-run annotation endpoints were not accessible through the available connector, so root cause remains unknown.

New launcher: `scripts/preflight_native_v46_local.py`. Commit `ed38c57d0b2bc189bcf47d7e20a7fb9913fb0deb`; exact Git blob SHA-1 `4360ec3f7e393729156273ff4fe17dd8f47b8989`. Script writes local JSON evidence; it never uploads it, dispatches an experiment, alters training source, runs a fresh seed, or changes a frozen verdict.

## Run from a complete repo checkout

PowerShell, with CPU PyTorch already installed in the selected Python environment:

```powershell
git fetch origin
git switch research/concept-formation-v1-2026-11-09
git pull --ff-only
python scripts/preflight_native_v46_local.py --output artifacts/v46_native_preflight_local.json
```

A nonzero exit means the integration gate has **not** passed. Read `artifacts/v46_native_preflight_local.json` for the checked source blobs, test stdout/stderr, exception and traceback. Do not proceed to reserved seeds on failure.

## What the launcher actually validates

1. Bytes of six locked existing files: V46 preregistration, experiment source, focused tests, workflow, native model, native QKV LoRA. It uses Git blob hashing with exact newline sensitivity, before doing any model work.
2. Existing 11 focused tests through actual repository imports (`python -m unittest discover -s tests -p test_native_verifier_feedback_v46.py -v`).
3. Development seed **64701 only**: separate train/validation/test actor-patient pairs, 256/96/128 rows, 512 balanced intervention triples, 512 balanced factor-equivalence labels, no excluded factor-state endpoints, and held-out states in test.
4. Two source-training steps and two factor-optimizer steps on **all six** predefined arms; exactly six task stage records per arm, correct action presentation counts and feedback usage accounting, frozen old-model and route checks, no old-label replay, and non-affine refusal.
5. A structured JSON result with `fresh_seed_execution: false`. A green smoke test means only **integration is functional**, not that V46 has learned a transferable representation.

## Next research gate (not performed)

Only after this real-module preflight passes, run the preregistered **development** experiment and examine all six arms, losses, source qualification, held-out factor recovery, retention, coverage, and process cost. Record any corrections and re-lock changed source/test/protocol blobs **before** touching fresh seeds. Then, and only then, run reserved fresh seeds 64801–64805 once under the registered procedure. Preserve draft PR #26 and all frozen Foundation/V45 outcomes. Do not substitute previously reported stand-in tests for native integration.

**Measured here:** launcher syntax and fail-closed path PASS; real repository tests/training **NOT RUN**.
