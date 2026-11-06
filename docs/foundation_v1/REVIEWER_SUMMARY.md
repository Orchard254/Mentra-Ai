# Foundation V1 — ONE-PAGE REVIEWER SUMMARY (2026-11-06)

**Prospective overall status:** **HARNESS COMMITTED / RUNTIME SELF-TEST BLOCKED / BASELINE NOT AUTHORIZED**. No new scientific result, no learned-skill or breakthrough verdict. Branch: `research/foundation-v1-2026-11-06`. Frozen numerical contract: `benchmarks/foundation_v1_thresholds.json`, prereg commit `cb163cea953b2a1601ab9925d77c00a3009891b4` (Git blob `9e29c876ec584a629da3aa2fc056b532be0d47bf`). Harness source `mentra/foundation_harness.py`, 14 unit tests `tests/test_foundation_harness.py`, and CI workflow are committed; latest source/test fix `9f7258983960f30f4421a54144a0de958add11a6`.

## Thresholds (proposed, committed BEFORE any future training)

| Metric | Frozen numerical gate |
|---|---|
| Scope | Primary ordered S01–S05 from 2 families; extension S06–S10 not a rescue |
| Mastery | Unrestricted T1 and T2 each >=95%; **every** length >=90%; 11 consecutive 250-example grids; 60,000-example/skill cap |
| Long-length generalization | T2 payload total lengths 48–63 (plus 2-byte cue within context 64); held-out starting tuples |
| Retention after every new skill | All prior mastered skills T1/T2 >=95% each; every length >=90%; drop <=2 percentage points from at-mastery scores |
| Marginal improvement | For each S02–S05: <=0.80 paired scratch examples, updates and wall time, plus <=0.75 trainable scalar slots; >=8/10 fresh paired seeds *jointly per skill* |
| Cumulative improvement | Through S05: <=0.80 sum-of-scratch examples, steps, wall time and parameter-update events in >=8/10 fresh seeds; one-time pretraining counted |
| Reproduction / breakthrough | Fresh 4801–4810, >=8/10 master+retain entire fixed chain and pass one terminal sealed T1/T2, with all marginal/cumulative requirements. Censored runs never imputed. |

## Gates — what actually passed

| Gate | Result |
|---|---|
| Historical locks/checkpoints preserved; new docs/thresholds committed | **PASS (repository inspection)** |
| 10-rule, two-family ladder, source authorization gate, retest/censor/fifth-stage sealed logic | **PASS (23/23 static source checks)** |
| 14 committed Python unit tests, including deliberate forgetting injection | **WRITTEN, NOT EXECUTED** |
| Pipefail deliberate-exit-41 shell control | **BLOCKED: never executed** |
| GitHub Actions self-tests and `if: always()` artifact evidence | **BLOCKED: downstream job skipped** |
| Naive baseline, new training, replay, add-ons, breakthrough | **NOT RUN / NOT TESTED** |
| Owner threshold approval | **NOT YET GIVEN; baseline remains blocked** |

## Exact deviations, errors, and verification limits

- GitHub Actions runs `42179952542`, `42180916901`, `42180920752`: prerequisite `fail-closed-gate` concluded **failure** with **0 steps**; dependent `selftest` **skipped** with **0 steps**. These are job status observations, not a passed negative-control test.
- Logs retrieval returned exact error excerpt: `NOT_FOUND: Error code: NOT_FOUND; Error: GitHub API error 404: ... <Code>BlobNotFound</Code><Message>The specified blob does not exist.` No Python error line/trace exists in retrievable logs because no Python step was recorded. The underlying infrastructure cause is **unverified**.
- A code-review correction to the harness moved primary sealed evaluation to S05 rather than after S10 (commits `89675c2`, `9f725898`); protocol thresholds were **not changed**.
- Cannot verify: runtime parsing/import/execution of 14 Python tests, deliberately injected forgetting detected in runtime, optimizer-step zero instrumentation, actual failure-propagation behavior, CPU/torch/numpy versions from CI, or artifact SHA readback. Static checks do not fulfill the runtime gate.

**Reviewer verdict:** `PREREGISTRATION_PASS` / `HARNESS_SOURCE_READY_FOR_RUNTIME_TEST` / `RUNTIME_SELFTEST_BLOCKED` / `BASELINE_NOT_AUTHORIZED` / `BREAKTHROUGH_NOT_TESTED`. **STOP — await verified zero-step runtime self-tests, then explicit owner approval of the committed thresholds.**
