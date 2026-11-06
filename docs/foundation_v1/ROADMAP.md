# Foundation V1 — Roadmap and Go/No-Go Gates (a1, 2026-11-06)

**Success condition:** Zero old-skill rehearsal, no forgetting, progressively lower **examples and optimizer steps** than scratch, gap-focused new data, and tests that cannot be passed by memorization. Confirm on >=5 fixed sequential skills from >=2 rule families, >=8/10 fresh seeds. **Synthetic successes remain RULE_LEVEL_ONLY until REAL_TEXT_BRIDGE passes.** No training or baseline authorized now.

## Locked 10-skill ladder
The exact operational law and illustrative start/continuation for every skill are preregistered in `AMENDMENT_a1_2026-11-06.md` (including the S04 append-only erratum). The original numerical contract's S01–S10 order is unchanged.

| Step | Skill | Family | Next-symbol rule on alphabet a=0…l=11 | Score after payload |
|---:|---|---|---|---:|
| 1 | S01 | periodic-2 | x[t]=x[t-2] | >=4 |
| 2 | S02 | recurrence | (a+b) mod 12 | >=6 |
| 3 | S03 | periodic-3 | x[t]=x[t-3] | >=6 |
| 4 | S04 | recurrence | (a-b) mod 12 | >=6 |
| 5 | S05 | periodic-4 | x[t]=x[t-4] | >=8 |
| 6 | S06 | recurrence | (a+2b) mod 12 | >=6 |
| 7 | S07 | periodic-5 | x[t]=x[t-5] | >=10 |
| 8 | S08 | recurrence | (2a+b) mod 12 | >=6 |
| 9 | S09 | periodic-6 | x[t]=x[t-6] | >=12 |
| 10 | S10 | recurrence | (a+2b+1) mod 12 | >=6 |

a,b above always mean the two prior indices `x[t-2],x[t-1]`. S01–S05 are primary; S06–S10 are extension and do not rescue S01–S05. All 10 currently have explicit unique cue bytes. A cue-supported result is explicitly **weaker routing evidence**.

## Gate 0A — Current runtime and construction preflight (NO optimizer)
- **GO** only if: a1 committed before any amended execution; exact 10 rule definitions/seed/scores reviewed; all 45 pairs and all scored positions covered by an exhaustive finite-state/start-tuple proof; 0 complete-input contradictory targets; zero exact encoded train/test overlap; 14 original + 8 a1 behavioral tests actually executed against committed source; deliberate-forgetting negative control fails a real retention gate; clean control passes; deliberate exit-41 is caught through pipefail; workflow syntactically validated by actionlint; results/trace archived.
- **NO-GO** if: any contradiction remains, actionlint failing, unreachable tests, unverified source identity, or GitHub runner blocker. Distinguish **local reconstructed mirror PASS** from **repository execution PASS**. Current result: **NO-GO / RUNTIME_SOURCE_NOT_VERIFIED**, despite separate pure-stdlib 45-pair local audit with no joint scored contradictions.
- Gate stops at `AWAITING_OWNER_BASELINE_APPROVAL`; it does not itself authorize training.

## Gate 0B — Understanding-probe design and shortcut feasibility (NO optimizer)
- Define complete held-out strata for unseen symbols *within a skill*, >24-token T2 lengths, absolute position shifts, and unseen combinations of known rules; specify canonical compositions, scoring indices, conflict resolution and baseline rows. Provide 0 full train/test sequence overlaps and reproducible split hashes.
- Run fixed-lookback and lookup shortcut on **every** mastery probe. If any shortcut meets >=95% overall and >=90% each length, **NO-GO `UNDERSTANDING_NOT_CERTIFIABLE_SHORTCUT_PASSES`**; redesign that test before calling it understanding. If any probe cannot be constructed with the current 12-symbol/64-context design, **NO-GO `UNDERSTANDING_PROBE_UNAVAILABLE`**. This is a feasibility outcome, not a training failure.
- **Current:** unseen-symbol-stratum and rule-composition-stratum are not yet implemented. Original split uses all 12 symbols across train; hence the old evaluation does not satisfy unseen-symbol testing. Do **not** call raw accuracy mastery under a1.

## Gate 1 — Naive sequential + paired scratch (FUTURE, separately approved)
- One fixed S01→S05 chain, >=2 families. Train skill 1 to numerically and structurally verified mastery, then each next; after each skill retest all previous without updates. Same-architecture matched scratch per new skill; assess original base and fresh seeds separately. No replay.
- **GO** only if owner authorizes explicit optimizer invocation after Gates 0A/0B pass, preregistered seed/stream/probe check passes and complete source-level safety instrumentation is reviewed. **NO-GO** on any blocker or missing trace. Baseline is a reference, not a breakthrough.

## Gate 2 — Mechanisms one at a time (FUTURE)
1. **Gap-only:** errors or uncertainty under preregistered threshold, deduplication, screened-candidate overhead. GO only if selection is truly gap-only, old-data rehearsal=0, retention and both cost ratios beat naive/scratch under frozen criteria. Else NO-GO.
2. **Frozen base + per-skill adapters:** separate go/no-go; base frozen, per-skill capacity/routing/storage exposed; 0 old examples. Report slots and wall/CPU only. NO-GO if routing secretly supplies a skill answer or retention is achieved by memorized per-skill lookup.
3. **Importance-weighted regularization:** separate go/no-go; importance estimates must be frozen, no replay data and no use of old task examples in optimizer. Independent matched seed tests; NO-GO if no joint gain.
4. **Replay reference:** report how many old examples restore retention; **never** classify as zero-rehearsal breakthrough, even when it wins.
5. **Combinations:** only later if individual mechanism decisions are already locked and owner approves; independently pre-register costs and controls.

## Gate 3 — Fresh five-skill confirmation
- Fresh frozen seeds 4801–4810, with no design tuning after inspecting results. >=8 of 10 seeds must meet ALL: full five-skill mastery with anti-shortcut probes, retention T1/T2 >=95%, each length >=90%, <=2-point original-mastery drop, **0 old rehearsal**; each S02–S05 examples and optimizer-step ratio <=.80 against paired scratch (same matched seed); cumulative examples/steps through S05 <=.80. Censored comparison stays inconclusive. Report exact paired sign-test p.
- **GO** to rule-level claim only if all joint requirements met; otherwise record NO_BREAKTHROUGH or INCONCLUSIVE_CENSORED. Label **STRONG_COST_WIN** if both marginal ratios <=.50 (informational, non-gating). Never gate wall time or parameter slots.

## Gate 4 — REAL_TEXT_BRIDGE (mandatory for Mentra claim)
- Small real-text controlled-pattern task, independently preregistered before inspection, with lexical novelty, role/composition novelty, length/position generalization, fixed-lookback/lookup controls, zero-old-data retention and paired scratch cost accounting; new untouched seeds.
- Pass all preregistered mastery, retention, no-rehearsal and examples/steps gates -> `MENTRA_BRIDGE_PASSED` claim limited to exact small task. Else remain `RULE_LEVEL_ONLY`.

## Gate 5 — Scale check / Month-two pivot
- Repeat winning rule-and-bridge test at **2–3 model sizes**; report any capacity failure or routing change. Do not infer scale transfer from 254,592 parameters alone.
- **Month-two decision:** if none of the zero-rehearsal mechanisms beats scratch jointly on retention and both gating costs, record `ARCHITECTURE_REVIEW_TRIGGERED`, change the learner or architecture, and treat this as an observed scientific result rather than "failure." No threshold loosening after viewing results.

## Immutable infrastructure and stop
Preserve pipefail deliberate-failure control, independent success dependencies, artifact upload `if: always()`, single concurrency-limited SHA-256 verifying/fetch-back publisher, complete CPU/runtime/toolchain logs, outcome-level controls, no weight saving, historical checkpoints locked, and exact sign tests. **STOP after A, B, C: no learning, no baseline, no weights touched.**
