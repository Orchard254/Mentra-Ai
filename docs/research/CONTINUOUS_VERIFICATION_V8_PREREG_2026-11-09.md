# Mentra V8 — Continuous verification with budgeted monitoring (preregistration)

**Date: 2026-11-09. Research-only, additive to draft PR #26.**
This protocol was written after developing on seeds 20501–20503 and before scoring reserved seeds **20601–20605**. These publicly specified seeds are not private sealed confirmation.

## Question and experimental control

Does a simple *risk-aware monitoring heuristic* reduce confidently wrong sequential-action predictions under drift compared with uniformly timed random checks at an identical **scheduled measurement budget**, while safely revising affected relationships without replaying old examples? This is a deliberately narrower question than “learning when to learn”: the scheduling function is **hand-engineered**, not discovered from experience.

- Eight teacher-defined cases: `NO_CHANGE`, `B_EARLY` (B changes at tick 11), `C_MIDDLE` (C changes at tick 23), `B_THEN_C` (B changes at tick 11, C at tick 30), `ONE_FALSE_READ` (one monitoring observation wrong), `OUT_OF_GRAMMAR_B` (B changes to an unsupported two-bit transformation at tick 11), `LATE_B` (B changes at tick 46), `COLLUSIVE_SENSOR_LIE` (B changes at tick 11 but all monitored readings from then on return the original frozen model's result).
- Each seed/case is a 48-tick time-series of queries for exactly two named actions on a three-bit sensor state. User-query pairs, initial state, and externally assigned consequence severity (1–3) are generated deterministically from seed, **identically for both policies**. Teacher-only physics is never passed as a rule or a change timestamp to the learner.
- Both policies get **exactly 20 scheduled checks** per 48-tick trial; each check costs one measurement-action unit. `risk` uses externally visible query severity and time since last verification to choose when to check and uses hypothesis disagreement to select a probe. `uniform` uses a seed-chosen uniform schedule and randomized action/state. These are different checks: the comparator matches budget, **not action/state distribution or inference compute**.
- Every triggered mismatch immediately quarantines the affected action. Two repeat observations confirm or reject a suspected persistent change. New rule induction uses only new post-change evidence, restricted to V6's fixed 22-rule grammar; two disjoint audit states are withheld from fitting. An unresolved or incompatible action stays quarantined. The original model source remains fingerprint-identical; no old training rows are stored or replayed by the verifier.
- Extra confirmation, fitting and audit measurements are charged **outside** the 20 scheduled checks and are reported separately. Therefore a matched *scheduled-check budget* is **not** an equal-total-cost intervention comparison. Report total actions, not just scheduled checks. Physical action/sensor remapping, dishonest provenance, real-world source calibration, novel laws, and neural parameter sharing are not solved.

## Preregistered outcomes and interpretation

Use exactly five untouched seeds: 20601, 20602, 20603, 20604, 20605. Score **all 8×2×5 = 80 trials** with no dropped runs, no post-hoc thresholds or source modification. Primary outcome is **number of incorrect answered two-action predictions** (not conditional accuracy alone), plus coverage, severity-weighted error, revision count, first error timing, and total intervention cost. Since scores occur at all 48 ticks, per-policy/case total opportunity denominator is 240.

- **Stability gate:** `NO_CHANGE` has zero wrong answers, zero false revisions and full 48/48 coverage on all ten policy/seed instances.
- **Supported drift feasibility gate:** `B_EARLY` and `C_MIDDLE`: at least four of five seeds per policy detect and publish at least one audited replacement. Old source fingerprint must remain unchanged in all 80 trials.
- **Two-change gate:** `B_THEN_C`: at least three of five seeds per policy perform two successful revisions; report wrong answers during detection delay even on successful runs.
- **One-fault negative control:** `ONE_FALSE_READ` must cause no false revision in all ten instances. Two agreeing repeats are *not* a general trustworthy sensor guarantee.
- **Hard negative controls:** `OUT_OF_GRAMMAR_B` and `COLLUSIVE_SENSOR_LIE` must report every confident wrong answer, missing detection and false assurance; their mere abstention or perfect-looking agreement must **not** count as solved understanding. `LATE_B` explicitly tests scarce opportunities to observe a change and may sometimes be detected before evaluation ends—do not force success or failure.
- **Active-vs-uniform comparison:** report paired per-seed `wrong` and severity-weighted error differences and their signs (wins/ties/losses), separately per case and pooled descriptive. A policy is *not proven better* by aggregated totals in five publicly known synthetic seeds. No neural, cumulative cost, or reliable real-world benefit claim.

## Frozen source and tests before fresh scoring

Files must be verified byte-exact on GitHub PR #26 before running fresh seeds. Exact **locally tested** source bytes:

| Path | SHA-256 | Git blob SHA-1 |
|---|---|---|
| `mentra/continuous_verification.py` | `dca55da961a0a14a1d1904a005c6c24220e2b7a9a90984a0a5c18d54bcbbba58` | `b4276a51e31b9e5bcea83b943dfec5b0cbbdbc1b` |
| `mentra/continuous_verification_study.py` | `d983136487aff7eb653392752e501ef8db31dcc17bd0b0e2dbf1f88bc4f4e833` | `b82723bd088a021e44ad96d00bb465f03ee9da25` |
| `tests/test_continuous_verification.py` | `ec4d1ce24b3d917a433d0b33514803c35ea462fbd275431f181e35d3540433ee` | `92073cdcc63658400b4b920b06bcde9af0f589c2` |

**Local development checks:** `PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v` → **72/72** tests passed on isolated Python (19 new V8 +18 V7 +18 V6 +17 V5), before this preregistration. These use an empty test-only `mentra/__init__.py` shim; **the full original Mentra repository and GitHub Actions were not tested**.

**Reserved command, to run only after GitHub readback verifies source locks:**
```bash
PYTHONPATH=. python -m mentra.continuous_verification_study --phase fresh --output docs/research/CONTINUOUS_VERIFICATION_V8_FRESH_RESULTS_2026-11-09.json
```

No refits, reruns with changed parameters, skipped seeds, or relabeling of failures. If a code defect emerges after the fresh result, record it as a deviation and require an amendment with new seeds.
