# Foundation V1 — ONE-PAGE REVIEWER SUMMARY (2026-11-06, amendment a1)

**VERDICT:** `A1_PREREGISTERED` / `LOCAL_RULE_PREFLIGHT_PASS_CUE_SUPPORTED_WEAKER_EVIDENCE` / `LOCAL_MIRROR_14_TESTS_PASS` / `GITHUB_ACTIONS_RUNTIME_BLOCKED` / `UNDERSTANDING_NOT_CERTIFIED` / `BASELINE_NOT_AUTHORIZED` / `RULE_LEVEL_ONLY` / `BREAKTHROUGH_NOT_TESTED`. No new training, optimizer run or weights. Branch `research/foundation-v1-2026-11-06`; first a1 commit `06a725bec490a48993b8a4e27afb3c416d753008`; append-only S04 example correction `b751677`. Original threshold prereg `cb163cea` untouched; additive machine-readable overlay `benchmarks/foundation_v1_amendment_a1.json`. Historical Mentra verdicts/checkpoints unchanged.

## A1 thresholds (new prospective precedence; never retroactive)

| Gate | Pass threshold |
|---|---|
| Fixed chain / replication | First S01–S05, >=2 rule families, >=8/10 untouched confirmation seeds; extension S06–S10 cannot rescue |
| Numeric mastery | T1/T2 >=95%; every length >=90%; 11 consecutive 250-example grids; <=60,000 training examples/skill; sealed once at S05 |
| Rule understanding | Four valid probes: unseen symbols, beyond-train lengths, shifts, unseen rule combinations; zero exact train/test sequence overlap; fixed-lookback **and** lookup controls on every test; passing shortcut blocks certification |
| Retention and no rehearsal | After every new skill, all older T1/T2 >=95%, each length >=90%, <=2-point drop; **0 old-skill optimizer examples**, rehearsal needed=0 |
| Marginal/cumulative cost | S02–S05 each <=.80 scratch **examples AND optimizer steps**; cumulative through S05 <=.80 of summed scratch for both, counting one-time pretraining; joint fresh-seed requirement |
| Strong label | <=.50 scratch examples **AND** steps: `STRONG_COST_WIN`, informational only |
| Report-only | Trainable slots, parameter-update events, wall time, CPU time, add-on storage; gap-fill efficiency/screening overhead |
| Scope | Rule success is `RULE_LEVEL_ONLY`; separately gated small real-text task required before any Mentra claim |

## Gate results and A runtime diagnosis

| Gate / run | Result |
|---|---|
| Amendment a1 first, charter/roadmap update | **PASS (commits)** |
| All 45 rule pairs and jointly scored lengths | **PASS LOCAL:** 6,840,900 pair-level starts; 1,752 compatible scored prefixes, **0** contradictory scored targets; all 10 unique cues. **Weak cue-supported evidence** |
| Zero exact full-sequence overlap | **STRUCTURAL START-KEY PROOF ONLY** under existing generator; no future actual-stream hash audit |
| Understanding generalization and shortcuts | **NO-GO:** unseen-symbol and composition probes missing; no complete shortcut comparison |
| Three original Actions runs `42179952542`, `42180916901`, `42180920752` | `fail-closed-gate` **failure**, `steps=[]`; `selftest` **skipped**, `steps=[]`; no logs |
| Reruns after workflow amendments `42183434915`, `42183590928` | **FAIL before any steps**; separate JSON gate `42183179084` also failed pre-step; precise runner/Actions cause **UNKNOWN** |
| Branch/trigger/permissions | Research branch exists, unprotected; push trigger matched workflow; YAML declares `contents: read`; repository-wide Actions settings and check-run annotations **not verifiable** through connector |
| actionlint | **NOT RUN:** no local executable; offline `go run` cannot retrieve module; CI never reached lint step |
| Original 14 Python tests | **14/14 PASS in reconstructed local verification mirror**, not a byte-identical private repo checkout; no CI certification |
| Forgetting injection / clean control | **LOCAL MIRROR PASS:** clean `RETAINED`; injected T2=.60 raises `RETENTION_GATE_FAILED_FORGETTING_DETECTED`; existing original test asserts negative retention result |
| Pipefail exit-41 test | **PASS LOCALLY:** `EXPECTED_GATE_FAILURE_CAUGHT`; CI pipefail never started |
| New 8 a1 tests / five arm planners | **COMMITTED, NOT EXECUTED against exact repository source**; arm planning prepared, no mechanism trained |
| Baseline, replay, architecture bridge and learning | **NOT RUN; NO OWNER AUTHORIZATION** |

**Diff request:** `cb163cea...aaf8c481` is **4 commits/8 files**, **NOT harness-only**: added `.github/workflows/mentra-foundation-selftest.yml`, `mentra/foundation_harness.py`, `tests/test_foundation_harness.py`, `docs/foundation_v1/REVIEWER_SUMMARY.md`; modified `MENTRA_WORKSTATE.json`, `docs/foundation_v1/WORKSTATE.md`, `logs/EXPERIMENT_LOG.md`, `logs/FOUNDATION_V1_EXPERIMENT_LOG.md`. Source's claimed 23 static checks are reconstructed explicitly in `STATIC_CHECKS_23.md`, **not** a runtime trace.

## Exact deviations/errors and what remains unverified

- No-step jobs: no step-level Python exception exists to quote. Failed prerequisite and skipped dependent job are direct API observations.
- Log retrieval: `NOT_FOUND: Error code: NOT_FOUND; Error: GitHub API error 404: ... <Code>BlobNotFound</Code><Message>The specified blob does not exist.`
- Check annotation access: `INVALID_ARGUMENT: Error code: INVALID_ARGUMENT; Error: HTTPError: 400: GitHub Fetch URL is not an allowed public GitHub repository or search endpoint. (Response: None)`
- Local actionlint attempt: `go: github.com/rhysd/actionlint/cmd/actionlint@v1.7.7: module lookup disabled by GOPROXY=off`
- First local mirror JSON reconstruction was malformed; exact local error: `json.decoder.JSONDecodeError: Expecting value: line 17 column 136 (char 1382)`; corrected local decimal notation, then **14 tests passed**. This error was **not** from the repository source.
- Unable to certify full repository self-test success, actionlint, actual CI environment and CPU/library versions, hosted runner settings, actual zero-rehearsal retention, unseen-symbol/composition/shortcut probes, source-identical training streams, any cost ratio, or real-text bridge. Reviewer conclusion: **STOP after A/B/C. No baseline or training.**
