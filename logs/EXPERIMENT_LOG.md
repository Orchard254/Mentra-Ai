# Mentra AI — Append-Only Experiment Log

Historical reconstruction from repository README, results, frozen protocols, live workstate and V0.41 compact/raw records, as of 2026-11-05. Each version occupies one entry. Missing versions are explicitly **unverified**, not presumed absent. Append corrections as dated entries; do not silently edit prior verdicts. The official model remains V0.3.

| Version | What ran | Headline result | Verdict |
| --- | --- | --- | --- |
| V0.3 | Local deterministic teacher: Who?/Action? lessons and retention | 12/12 Who?, 11/12 Action? independent final on restricted grammar | OFFICIAL RELEASE; narrow capability only |
| V0.4a | Teacher-authored paraphrase lesson | Untrained forms 38.1% pre → 28.6% post (42-case diagnostic) | NOT PROMOTED |
| V0.5 | Copy 2–4-character strings from nine-symbol alphabet | 89/90 unseen strings; older QA 24/24; unfamiliar-name/action extraction 0/12 each | RESEARCH ONLY, not semantic extraction |
| V0.6 | Novel short-span extraction on a fixed sentence template | Independent final 0/90 → 48/90; two prior QA/copy skills regressed | RESEARCH ONLY, not promoted |
| V0.7 | Syntax generalization beyond trained formats | 36/288 new-format answers vs 5/288 source; validation 2/192 | NEGATIVE for reliable structural transfer |
| V0.8 | Component-diverse vs restricted-format curriculum | 497/704 vs 236/704 seed 808; 508/704 vs 211/704 seed 809 | NARROW SYNTHETIC RECOMBINATION; not promoted |
| V0.9 | First/last agent/action across two events | 274/768 varied vs 171/768 fixed; all-four-correct 1/192 | JOINT RULE NOT MASTERED |
| V0.10 | Grouped contrastive vs ordinary two-event lessons | 26/96 vs 22/96 seed 1012; 11/96 vs 8/96 seed 1013 | SMALL GAIN; not mastery/promotion |
| V0.11b | Frozen unseen-format audit of four V0.10 models | 0/192 all-four-correct for every source model | NEGATIVE, no training |
| V0.12 | Fixed vs eight varied synthetic sentence structures | Seed 1212 5/128 vs 0/128; seed 1213 0/128 both | NOT PROMOTED |
| V0.13 | Rehearsal-coverage audit and two-seed diagnostic | Corrected starvation of earlier skills; first-actor forgetting remained | PARTIAL RETENTION, no release |
| V0.14 | Strict per-role retention, 40-update pilot | 0/72 complete validation in both arms; >20pp prior-role regressions | STOPPED; 240-update plan cancelled; final not opened |
| V0.15 | Gradient-interference audit; no model training | Negative gradient dot products in 8/12 and 11/12 pairs | DIAGNOSTIC, not causal proof |
| V0.16 | Equal-minibatch rehearsal/clipping optimization probes | 0/72 complete in each strategy | NEGATIVE; post-hoc exposed validation |
| V0.17 | Tiny four-sentence four-role fit | 4/4 complete at step 40 on training set | IN-SAMPLE MEMORIZATION ONLY |
| V0.18 | Known-word recombination and new-format test | 7/8 complete known-format recombinations; 0/8 and 0/16 for changed formats | STRUCTURAL TRANSFER FAILED |
| V0.19 | Fixed vs varied format under strict retention | Varied 2/24 complete in one seed; all checkpoints lost older skills | NO QUALIFIED CHECKPOINT; final sealed |
| V0.20 | AdamW LR 0.00035 vs 0.00010 | Low-rate fit 13/16 in both seeds and passed old-role gates | NARROW IN-SAMPLE IMPROVEMENT; no promotion |
| V0.21 | Low-rate structural transfer across two new formats | First format 8/8, second 0/8; strict both-format gate failed | NO QUALIFIED CHECKPOINT |
| V0.22 | Post-hoc separator/format ablation | Changing ':' to '/' lowered full answers 2.25/4 on average | FORMAT FRAGILITY DIAGNOSIS |
| V0.23 | Two-seed position-jitter experiment and replication | Non-timing results reproduced; no full retention gate | RESEARCH ONLY, no release |
| V0.24b | Matched-length spaces-only vs spaces/underscores | Shift +5: 7/12 vs 2/12; base 10/12 vs 12/12 | TRADEOFF; not promoted |
| V0.25 | Paired vs shuffled voice/negation lesson | Unseen passive-negative polarity 0/48 both arms | COMPOSITION FAILED |
| V0.26 | Lexical bridge did-not vs was-not | Passive-negative polarity 46/48 with bridge; all-four correct 1/48 | NARROW EXPOSURE EFFECT; role binding unresolved |
| V0.27 | Direct QA vs multi-slot relation-record supervision | 29/160 all-four vs 0/160 records; 35/160 valid records | RECORD APPROACH REJECTED |
| V0.28 | Initial single-agent pilot scorer issue | Retention-scorer type bug; superseded by corrected V0.28b | DO NOT USE AS FINAL |
| V0.28b | One-pattern agent lesson under per-skill retention | 40/40 training, 24/24 validation in both seeds; older actions regressed | MASTERY GATE FAILED; sealed final unopened |
| V0.29 | 50% vs 25% old-skill replay | 40/40 and 24/24 by step 160; action retention failed both seeds | NEGATIVE; final sealed |
| V0.30 | Old-order replay first12 vs full840 | 24/24 agent validation; historical retention gates all failed | NEGATIVE; sampling defect identified |
| V0.31 | Read-only official V0.3/research V0.10 pattern inventory | Familiar Who?/Action? 12/12; weak prefix robustness | NO BROAD MASTERY CERTIFIED |
| V0.32 | No independently verifiable run in reviewed GitHub materials | No supported numeric result | UNVERIFIED; no invented verdict |
| V0.33 | No independently verifiable run in reviewed GitHub materials | No supported numeric result | UNVERIFIED; no invented verdict |
| V0.34 | No independently verifiable run in reviewed GitHub materials | No supported numeric result | UNVERIFIED; no invented verdict |
| V0.35 | No independently verifiable run in reviewed GitHub materials | No supported numeric result | UNVERIFIED; no invented verdict |
| V0.36 | 4-byte bracket/parenthesis delimited copying; two related lineage descendants | Seed 3601 final [62/64,64/64]; seed 3602 [61/64,62/64] | QUALIFIED RESEARCH-ONLY P00; lineages not independent |
| V0.37 | Marked-span amid distractors from two V0.36 descendants | Seed 3601 final 144/144; seed 3602 127/144 with 3/6 cells below 22/24 | JOINT GATE FAILED; no promoted checkpoint |
| V0.38 | No independently verifiable run in reviewed GitHub materials | No supported numeric result | UNVERIFIED; no invented verdict |
| V0.39 | Frozen checkpoint repeat/cycle3 probe and scratch constant positional offset pilot | Frozen checkpoints failed 95%; constant scratch 425/425 across five seeds | FROZEN PROBES CLOSED; constant narrow success |
| V0.40 | Constant no-offset and repeat2 scratch 5-seed study | Constant 425/425; repeat threshold 1100±200 examples; length6 12/170 errors | REPEAT-ONLY BASELINE ACCEPTED |
| V0.41 | Repeat offset ablation and A/B/C cycle3 forward transfer | Repeat nooffset 850±122 vs offset 1050±100; cycle3 joint passes A 3/5, B 2/5, C 1/5; B faster 2/5 | FINAL OWNER VERDICT: TRANSFER CRITERION NOT MET |

## Locked V0.41 adjudication — 2026-11-05
Owner finalized **TRANSFER CRITERION NOT MET**. V0.41 code/protocol/raw/summary are immutable. V0.42 protocol is preregistered only; no training, successor, replay, composites, T3 or checkpoint promotion authorized.

## 2026-11-05 — V0.42 a4 owner adjudication, quarantine, data recovery and output channel

**NO new training results recorded by this entry.**

- `benchmarks/v0.37_results.json`: **KNOWN_TRUNCATED**, invalid JSON at line 1000, 25,281 bytes. Historical headline independently retained only in `MENTRA_WORKSTATE.json` and this experiment log: seed3601 **144/144**, seed3602 **127/144**, three of six cells under 22/24; no full per-example raw reconstruction claimed.
- `benchmarks/v0.39_frozen_T1.json`: **KNOWN_TRUNCATED**, invalid JSON at line 1000, 25,678 bytes. Surviving headline in this log: frozen repeat/cycle3 checkpoints failed joint 95%; separate valid `benchmarks/v0.39_constant_offset_pilot.json` covers constant-scratch **425/425** across five seeds. Broken frozen T1 raw distribution cannot be recovered from the report.
- `benchmarks/v0.40_heldout_symbol_sets.json`: **KNOWN_TRUNCATED**, invalid JSON at line 1000, 10,874 bytes. Original split counts from this log and `benchmarks/v0.40_summary.json` survive: 17 unordered pair holdouts (34 ordered), 55 unordered triple holdouts (330 ordered), and V0.40 repeat threshold **1100 ± 200** examples; constant **425/425**. The original path is immutable.
- Accepted recovery: `benchmarks/v0.40_heldout_symbol_sets_repaired.json` (new file), historically complete Library copy with provenance, original generator seed matching, and **independent** literal V0.40 report-text heldout-set equality. a3 sealed selection Python seed4299 re-derives the exact committed 24 keys; no replacement.
- A throwaway 2,000-line commit test (`fe89a82d0d1e8c6e3e09097f3f2090d1a3f50303`) returned **2,000/2,000 lines**, parse succeeded and content matched exactly; no observed 1,000-line commit truncation. New V0.42 run output must be minified one-line JSON, paired-seed Jobs, uploaded as Actions artifacts and Git-committed with readback/parse/SHA verification.
- The three explicitly quarantined historical JSONs are not required by V0.42. Any other parse/hash/stream/gradient/memorizer failure remains blocking. **No V0.37/V0.39 repairs, no altered architecture/optimizer/dataset or mid-run research changes.**

## 2026-11-05 — V0.42 final owner adjudication: COMPLETED_WITH_DEVIATION (PROVISIONAL / NOT CERTIFIED)

- Owner-locked result: ten paired seeds 4201–4210; 20 per-arm minified JSONs recovered, uploaded/published, parsed and matched remote SHA-256. Aggregate `benchmarks/v0.42_runs/v0.42_a4_final_summary.json` with SHA-256 `c7ed0432396cb10cf2b5571339a61c450501c1e3c37786b096cd55f7a8cfec29`.
- Frozen numeric labels **PROVISIONAL ONLY**: `OFFSET_HELPS` under a3 6 offset-only durable/0 no-offset-only; `CYCLE3_NOT_RELIABLY_LEARNED_UNDER_THIS_SETUP` under a4 6/10 offset durable and 0/10 no-offset durable (<8/10 each); 7/10 first offset joint pass, 0/10 first no-offset joint pass. No certified cycle-3 mastery and no positive transfer inference.
- Required control FAILED: seed4201 rerun (a5) not equal to original excluding only wall-clock; first numerical mismatch `curve[7].train_batch_loss`: 1.6972849369049072 vs 1.6972848176956177. No-offset differed in 1,134 parsed fields beyond wall-clock; intermediate T2 at 61,500 examples 172/408 original vs 171/408 control. Root cause compatible with hosted-runner floating point non-bit-reproducibility; exact mechanism not established. The control step `python mentra/v042_a5_control_check.py | tee a5_control_comparison.log` masked Python's failing exit code (missing `set -o pipefail`); dependent seed jobs proceeded when owner required STOP. **Deviation cannot be silently repaired by retroactive tolerances.**
- Approved consequence: record V0.42 as **COMPLETED_WITH_DEVIATION / provisional / NOT certified**, do not edit base/a1/a2/a3/a4/a5/a5b or relabel existing results; source files unchanged, no weights saved, no more V0.42 training.
- Infrastructure research lessons (not executed): `set -o pipefail` on EVERY gated shell step; control as standalone prerequisite GitHub Actions job with `needs` and `if: success()` and reliable nonzero exit; future outcome control must preregister first-pass index / durable flag / terminal T2 tolerance before any training, because hosted runners did not show bit-exact scientific JSON equality.
- New active task: **V0.43 READ-ONLY ANALYSIS**, using the 20 already verified JSONs only. Transfer/replay/successor/T3 and new training remain BLOCKED.


## 2026-11-05 — V0.45 CONFIRMATORY accepted; Stage 3 verdict
- 30 records (10 seeds × A scratch, B repeat2 pretrained, C constant pretrained), verified per-artifact SHA-256 and remote readback. Source benchmarks/v0.45_results.json; final docs/V0.45_CONFIRMATORY_FINAL_REPORT.md; preregistration SHA-256 4cd38b1365d14e68cd20c946ac74bd31ef18425f5bfe18cd0971d557ed5037b.
- Cycle3 median acquisitions **A 3,750 / B 17,125 / C 13,375** examples. B and C slower in 10/10 pairs each, exact two-sided sign-test p=0.001953125 each; median ratios B/A=4.3025×, C/A=3.3353×. Both **NEGATIVE_TRANSFER_CONFIRMED**. Scratch sanity band [3,000,6,000] PASSED; no censoring.
- Sealed terminal T2 (24 triples × 17 lengths × 10 seeds/arm): A **3,521/4,080 (86.299%)**, B **3,516/4,080 (86.176%)**, C **3,533/4,080 (86.593%)**; diagnostic only. T1 threshold streak-breaks: A 0; B 2 (4303 at 20,500 after 3 passing points; 4308 at 15,250 after 2); C 3 (4302 at 15,750 and 16,250, each after 1; 4310 at 16,500 after 3). Definition: drop of unrestricted T1 below .95 after one or more passing points but before 11 consecutive 250-grid passing points; all arms eventually acquired.
- B repeat2 pretrained **1,000 examples/seed**, C constant **250 examples/seed**; same 12-symbol alphabet abcdefghijkl; random offsets ON; batch=25, AdamW LR=.0005; new optimizer upon entering cycle3, model weights retained. **Pre-cycle3 step-0 loss was not recorded**. First saved batch loss is at 250 examples, not at optimizer step zero.
- Cycle3 examples at STOP (seeds 4301–4310): A [6000,7000,6000,7500,6250,6750,6000,6000,6250,7250]; B [18250,19500,23250,19750,20750,20250,16750,18000,20250,19500]; C [10750,19250,16500,15500,14500,17250,8750,12750,16250,19500]. Acquisition excludes ten follow-up grids = 2,500 examples.
- **Owner verdict:** Stage 3 sequential single-rule pretraining→forward transfer **FAILED under V0.45 protocol**. V0.41 unchanged, V0.42 NOT CERTIFIED; no promotion. V0.46 preregistration/preflight only authorized; STOP for owner approval before training.

## 2026-11-06 — Foundation V1, preregistration only
New phase supersedes V0.47 as next job. Charter, fixed 10-rule ladder and numerical gates preregistered before any foundation training. Separate foundation experiment log: logs/FOUNDATION_V1_EXPERIMENT_LOG.md. **NO baseline training, no replay, no add-on work, no model weights saved.** V0.46 primary final report INCONCLUSIVE_PRETRAIN unchanged. Harness self-tests and explicit owner approval are prerequisites to launching Gate 1.

## 2026-11-06 — Foundation V1 zero-step harness self-test attempt: BLOCKED / NO RUNTIME VERDICT
- **Thresholds preregistered before all foundation work:** commit `cb163cea953b2a1601ab9925d77c00a3009891b4`; `benchmarks/foundation_v1_thresholds.json` Git blob `9e29c876ec584a629da3aa2fc056b532be0d47bf` (unchanged after harness commits).
- **Harness/test code commit:** `926b5e19f671d553b37c13d99832f0d9c844e736`; follow-up fixed primary five-skill sealed evaluation at S05 and added 14th regression test, commits `89675c21cbd7ef6eccbe57b5a5578c34f80017f1`, `9f7258983960f30f4421a54144a0de958add11a6`.
- **Static code/contract inspection:** 23/23 explicit structural assertions passed using remote source text and parsed threshold JSON; **not executable unit-test results**. 14 Python unit-test methods were committed (including deliberate .98 → .70 forgetting mutation and authorization/pipefail code-presence checks).
- **Actual GitHub Actions attempts**: `42179952542`, `42180916901`, `42180920752` each completed `failure` before its `fail-closed-gate` job reported ANY steps (`steps: []`, 0). Each downstream `selftest` job was `skipped` with 0 steps. No Python test ran; no deliberate-failure shell test is verified; no test artifact was created. The separate repo-wide JSON integrity run `42179412733` also failed without job steps.
- **Exact fetch-workflow-job-logs error excerpt**: `NOT_FOUND: Error code: NOT_FOUND; Error: GitHub API error 404: ... <Code>BlobNotFound</Code><Message>The specified blob does not exist.` This is the connector's retrieval error, **not a Python traceback**. A specific cause of the pre-step Actions failure cannot be determined from available records.
- **Verifications that remain unperformed:** 14/14 Python unit-test execution and assertion results, intentional forgetting runtime detection, shell failure propagation, actual artifact upload/readback, CPU runner libraries/config provenance. The source-level checks do not substitute for these.
- **Training:** foundation baseline **NOT RUN**, 0 authorized optimizer steps, no model checkpoint loaded, modified, saved or promoted. Breakthrough **NOT_TESTED**. No replay/add-ons/combinations attempted.
- **Verdict:** `FOUNDATION_DOCUMENTS_COMMITTED`, `THRESHOLDS_PRECOMMITTED`, `HARNESS_COMMITTED_STATIC_CHECK_PASS`, `RUNTIME_SELFTEST_BLOCKED`, `BASELINE_NOT_AUTHORIZED`, `STOP_AWAITING_OWNER`. No owner approval of numeric thresholds has been inferred.


### 2026-11-06 — Foundation V1 amendment a1 (read-only/local preflight; NOT training)
See `logs/FOUNDATION_V1_EXPERIMENT_LOG.md` and `docs/foundation_v1/REVIEWER_SUMMARY.md`. Owner a1 first committed `06a725b`: zero old-data rehearsal, understanding probes and real-text bridge, examples/steps-only cost gates and 50%-of-scratch informational strong label. Local exhaustive 45-pair rule preflight gave 0 scored contradictions (cue-supported weaker evidence), but full understanding certification incomplete. Original 14 zero-step cases passed on a **reconstructed local mirror only**; GitHub Actions original runs and amended reruns failed before any steps, cause unknown. actionlint unverified. No training/baseline/weight changes; historical V0.41/V0.42/V0.45/V0.46 adjudications unchanged. STOP after A/B/C.
