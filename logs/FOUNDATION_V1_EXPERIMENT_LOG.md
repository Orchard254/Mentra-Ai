# Foundation V1 — Experiment Log (append only)

## 2026-11-06: foundation prerequisite specification
- **Activity:** preregistration of new project goal, fixed ten-rule ladder, mastery/retention/cost/breakthrough thresholds and negative-control plan.
- **Outcome:** `THRESHOLDS_PROPOSED_NOT_APPROVED`; zero new foundation training runs; no baseline or mechanism attempted.
- **Prior science:** V0.45 `NEGATIVE_TRANSFER_CONFIRMED` for B/C under its own protocol; V0.46 a2 `INCONCLUSIVE_PRETRAIN`. No retroactive changes.
- **Next authorized scope:** write and self-test CPU harness with *no optimizer.step*, commit evidence; STOP for owner review.
- **Known design limitation:** recurrent held-out starting tuples can occur as internal transitions. All training is cue-supported, not language comprehension or causal inference.

## Harness self-test entry
- `PENDING_EXECUTION` (replace by dated append after actual tests; never invent counts or success).

## 2026-11-06 — Foundation V1 zero-step harness self-test attempt: BLOCKED / NO RUNTIME VERDICT
- **Thresholds preregistered before all foundation work:** commit `cb163cea953b2a1601ab9925d77c00a3009891b4`; `benchmarks/foundation_v1_thresholds.json` Git blob `9e29c876ec584a629da3aa2fc056b532be0d47bf` (unchanged after harness commits).
- **Harness/test code commit:** `926b5e19f671d553b37c13d99832f0d9c844e736`; follow-up fixed primary five-skill sealed evaluation at S05 and added 14th regression test, commits `89675c21cbd7ef6eccbe57b5a5578c34f80017f1`, `9f7258983960f30f4421a54144a0de958add11a6`.
- **Static code/contract inspection:** 23/23 explicit structural assertions passed using remote source text and parsed threshold JSON; **not executable unit-test results**. 14 Python unit-test methods were committed (including deliberate .98 → .70 forgetting mutation and authorization/pipefail code-presence checks).
- **Actual GitHub Actions attempts**: `42179952542`, `42180916901`, `42180920752` each completed `failure` before its `fail-closed-gate` job reported ANY steps (`steps: []`, 0). Each downstream `selftest` job was `skipped` with 0 steps. No Python test ran; no deliberate-failure shell test is verified; no test artifact was created. The separate repo-wide JSON integrity run `42179412733` also failed without job steps.
- **Exact fetch-workflow-job-logs error excerpt**: `NOT_FOUND: Error code: NOT_FOUND; Error: GitHub API error 404: ... <Code>BlobNotFound</Code><Message>The specified blob does not exist.` This is the connector's retrieval error, **not a Python traceback**. A specific cause of the pre-step Actions failure cannot be determined from available records.
- **Verifications that remain unperformed:** 14/14 Python unit-test execution and assertion results, intentional forgetting runtime detection, shell failure propagation, actual artifact upload/readback, CPU runner libraries/config provenance. The source-level checks do not substitute for these.
- **Training:** foundation baseline **NOT RUN**, 0 authorized optimizer steps, no model checkpoint loaded, modified, saved or promoted. Breakthrough **NOT_TESTED**. No replay/add-ons/combinations attempted.
- **Verdict:** `FOUNDATION_DOCUMENTS_COMMITTED`, `THRESHOLDS_PRECOMMITTED`, `HARNESS_COMMITTED_STATIC_CHECK_PASS`, `RUNTIME_SELFTEST_BLOCKED`, `BASELINE_NOT_AUTHORIZED`, `STOP_AWAITING_OWNER`. No owner approval of numeric thresholds has been inferred.
