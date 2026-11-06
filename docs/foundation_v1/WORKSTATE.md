# Foundation V1 — Human-readable Workstate

**Active track:** `foundation_v1`; replaces V0.47 as the next job only. **Owner gate:** no baseline until approval of `benchmarks/foundation_v1_thresholds.json` after harness self-tests.

**Current expected status:** `FOUNDATION_THRESHOLDS_PREREGISTERED_PENDING_HARNESS_SELFTEST`; training authorized: **false**; baseline launched: **false**; weights modified or saved: **false**.

**Tasks now:** verify existing immutable repo history; commit predeclared thresholds and this charter/protocol/roadmap/decision/log/workstate; build separate `mentra/foundation_harness.py` with deterministic generators, strict costs and retention; test deliberate injected forgetting, censor edge, SHA and leak controls. Publish selftest trace and stop. **No optimizer step and no workload run.**

**Unchanged locked tracks:** V0.41 not met, V0.42 provisional not certified, V0.45 B/C negative transfer, V0.46 inconclusive pretraining, text-role work paused. Official V0.3 SHA remains unchanged. Older `MENTRA_WORKSTATE.json` tracks remain present with historical details, not rewritten.

**Future order (not yet authorized):** naive sequential baseline -> owner go/no-go -> replay -> owner go/no-go -> frozen base plus per-skill add-ons -> owner go/no-go -> combinations -> fresh confirmatory seeds.

## 2026-11-06 — Actual verification outcome
- Threshold contract `benchmarks/foundation_v1_thresholds.json` committed first at `cb163cea953b2a1601ab9925d77c00a3009891b4`; 14 Python self-test methods and CPU harness committed on branch `research/foundation-v1-2026-11-06`.
- A 23/23 **static source inspection** passed; this is NOT runtime self-test verification.
- GitHub Actions self-test workflow runs `42179952542`, `42180916901`, `42180920752` failed before executing any steps: prerequisite `fail-closed-gate` failed with `steps=[]`, dependent `selftest` skipped. Logs API gave HTTP 404 `BlobNotFound`. Cause not independently ascertainable.
- `RUNTIME_SELFTEST_BLOCKED`; deliberate forgetting injection **not demonstrated at runtime**. No foundation optimizer steps; no naive baseline; no weights. Owner threshold approval and a verified actual harness runtime are required prior to Gate 1.
- Reviewer summary: `docs/foundation_v1/REVIEWER_SUMMARY.md`. STOP.
