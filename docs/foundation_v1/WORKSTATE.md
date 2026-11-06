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

## 2026-11-06 — Amendment a1 A/B/C closure (prospective)
- First a1 commit `06a725bec490a48993b8a4e27afb3c416d753008`, then append-only S04 illustrative correction, machine-readable a1 override, five-arm **planning** API, 8 additional zero-optimizer tests, 45-pair exhaustive preflight script, updated workflow, charter, roadmap, decisions and reviewer summary. Original prereg JSON unmodified.
- **LOCAL_RULE_PREFLIGHT_PASS_CUE_SUPPORTED_WEAKER_EVIDENCE**: 6,840,900 pair-projected seed enumerations, 1,752 jointly compatible scored prefixes, 0 contradictory targets, 0 complete cue-labelled cross-skill collisions. Existing cue makes routing weaker evidence. Unseen-symbol/composition probes and full shortcut controls still missing, so **UNDERSTANDING_NOT_CERTIFIED**.
- **LOCAL_MIRROR_14_TESTS_PASS:** exact 14 logical original cases replicated in a reconstructed local verification mirror; `Ran 14 tests in 0.426s / OK`. Clean retention passed; deliberate forgetting raised `RETENTION_GATE_FAILED_FORGETTING_DETECTED`; local pipefail printed `EXPECTED_GATE_FAILURE_CAUGHT`. Not a byte-identical repository checkout or source CI certification.
- **GITHUB_ACTIONS_RUNTIME_BLOCKED:** new runs `42183434915` and `42183590928` still fail before any steps. Job logs 404 `BlobNotFound`; check annotations and actionlint not verifiable. Exact root cause unknown. Do not change no-training verdict.
- **Baseline hard-blocked:** after legacy checks, `verify_authorization` now stops with `BASELINE_BLOCKED_A1_UNDERSTANDING_PROBES_UNIMPLEMENTED`. 0 authorized foundation optimizer steps; no baseline, replay reference, new mechanism training, or saved weights.
- The owner asked to STOP after A, B and C. Current state: `A1_PREREGISTERED`, `RULE_PREFLIGHT_PASS_LOCAL_ONLY`, `RUNTIME_SOURCE_NOT_CERTIFIED`, `RULE_LEVEL_ONLY`, `BREAKTHROUGH_NOT_TESTED`. See `docs/foundation_v1/REVIEWER_SUMMARY.md`.
