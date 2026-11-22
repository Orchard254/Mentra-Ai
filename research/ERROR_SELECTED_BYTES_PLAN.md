# Error-selected byte minimal pairs — pre-registered (2026-11-22)

Status: **pre-registered, not started**. This is the ONE combination the cross-mechanism
synthesis (research/COORDINATION_DISCRIMINATOR.md) found untried: apply the recipe that
PASSED verification/abstention/retention-repair (student's own errors → minimal pairs →
rehearsal → retention gate) to byte emission. Every prior byte-emission arm used RANDOM or
uniform drills (staged_byte_curriculum.py:73); error selection was never used there.

## Evidence chain
- What worked: verify c9d34705 95%, abstention 508a4420 97.5%, retention repair 98cec6c3 —
  all used the student's OWN wrong answers to select training content
  (UNCERTAINTY_LOOP_EVIDENCE.md). The NEGATIVE_FACTS two-fact contrast showed minimal pairs
  (only the decisive token differs) break a shortcut that generic data couldn't (53%→95%).
- What failed: 10 byte-emission/novel-word arms (63-88%, all rejected). All used random data.
- Error taxonomy (byte_cap_decoding report): 14/19 greedy errors are repetition-attractor
  byte substitutions (gpnlaf→ghnlaf); failures are single contested BYTES.
- Coordination probe SUPPORTS: a partial multi-byte plan is distributed in the state; 36
  positions where probe holds correct byte but greedy drifts — a readout/coordination issue
  at contested positions, exactly where minimal pairs act.

## Hypothesis (falsifiable)
Deriving byte drills from the student's OWN substitution errors — and minimal-pairing the
contested byte against the frequent alternative across contexts — teaches the output pathway
to select the correct byte where it currently drifts, where random drills did not.

## TWO-STAGE decision (prove the idea before the expensive run)
### Stage 1 — cheap scratch discriminator (READ-ONLY, temp dir, scratch model)
1. Train a scratch foundation model on N=50000 random strings to the known baseline
   (~0.73 greedy / 0.95 TF) — SANITY, must reproduce.
2. Identify its OWN substitution errors on a held slice: the contested byte position and
   the frequent wrong byte it emits (e.g. expected 'os'→emitted 'on').
3. Build ERROR-SELECTED minimal-pair drills: for each contested byte, pairs of strings
   differing ONLY at that byte, spanning frequent vs rare alternatives; fine-tune a fresh
   scratch model (or the same) on these + baseline data.
4. Compare GREEDY held exact to the 0.73 baseline on the SAME held slice.
FIXED BAR: PASS iff error-selected drills lift greedy held exact ≥0.85 (a clear jump;
the synthesis set ≥0.90 for the SS/PR signals — here we use ≥0.85 because minimal pairs
are a smaller, targeted intervention) AND baseline sanity holds. FAIL ≤0.80 → record
negative, do NOT run Stage 2.

### MANDATORY REVIEW GATE before Stage 2 (owner instruction 2026-11-22)
No expensive CPU run starts until the Stage 1 result and the proposed Stage 2 setup have
been independently reviewed: an adversarial reviewer checks (a) the Stage 1 baseline sanity
and bar were honest and not a metric artifact, (b) the error-drill construction truly uses
the student's own errors and has no train/exam leakage, (c) the Stage 2 gates/lineage/
retention plan are sound and the wrapper is fingerprint-safe. Only after that review is clean
(and the owner notified) does the full curriculum launch. This prevents a costly run on a
false premise — the exact discipline that has protected the accepted lineage so far.

### Stage 2 — in-lineage curriculum (only on Stage 1 PASS + clean review)
From accepted parent `98cec6c3…`, fresh AdamW, 15% replay, full rehearsal, fingerprint-safe
wrapper, fixed gates:
| Gate | Bar |
|---|---|
| novel_exam.py natural novel (official exam, both directions) | ≥0.95 |
| every existing guard | each ≥0.95 |
| termination | 1.0 every exam |
| retention | inside +0.40 |
| lineage | exact parent, accepted student protected |

## Governance
Owner granted full authorization; engineering safety holds: fingerprint-safe, accepted
student protected, gates fixed before runs, negatives preserved. No reserved module,
expansion, or tokenizer change. Accepted 98cec6c3 intact.

## Pre-run review of Stage 1 harness (2026-11-22, done while baseline trained)
Independently inspected temp/errsel_bytes/{common.py,stage1.py} BEFORE any result existed:
- Strict metric (common.py:76-123): break-on-EOS greedy, bucketed by prompt length (no
  padding shift), finished rows isolated — mirrors the reference decode.py. Sound.
- Error analysis (stage1.py:107-155): diagnostic slice = held_w[EVAL_N:EVAL_N+n_diag],
  disjoint from the 100-word eval slice; confusions = model's OWN (expected,wrong) bytes.
- Drills (stage1.py:157-210): true minimal pairs (identical context, only contested byte
  differs), `forbidden = set(held_w)` (line 178) blocks ALL held words from training
  (line 196 check). No leakage.
- Fine-tune (stage1.py:226-283): loads baseline.pt, mixes drills+replay by p_drill,
  evaluates on the SAME fixed held slice; a --p_drill 0 control (run_finetunes.ps1)
  isolates the drill effect. Sound.
- Baseline sanity check built in (stage1.py:89): flags BROKEN if held_harness outside
  0.60-0.85. Verdict bar (≥0.85 pass / ≤0.80 fail) is pre-registered in the plan.
Review: SETUP CLEAN — the Stage 1 result can be trusted. (Stage 2 still needs its own
review gate before the expensive run.)

## Stage 1 RESULT (2026-11-22) — mechanism NEGATIVE/INCONCLUSIVE (no mechanism-specific benefit)
Ran each stage FOREGROUND with long timeouts (detached/Tee-Object capture failed repeatedly).
Artifacts in temp/errsel_bytes/{results.json,report.md}. All stages produced; baseline sanity
OK (0.73 harness/strict, tf 0.952, reproduces recorded baseline). Error analysis: 207/1000
substitutions, top confusions i→b, w→q, v→r, i→n, ... Built 3570 minimal pairs (7076 rows).

| config | p_drill | harness 0.73→ | strict 0.73→ | tf |
|---|---:|---:|---:|---:|
| control (replay only) | 0.0 | 0.86 (+0.13) | 0.86 (+0.13) | 0.978 |
| main (error drills) | 0.5 | 0.84 (+0.11) | 0.86 (+0.13) | 0.977 |

HONEST INTERPRETATION (after independent review, ses_dfdd3f76cffe1btaQ0YEz3NEpT):
- The mechanical "overall PASS" is an ARTIFACT: report.py:31,56-61 picks configs[0] after
  sorting glob("finetune_*.json"); "control" sorts before "main", so the headline PASS is the
  replay-only arm. The pre-registered bar (plan :36) is on ERROR-SELECTED drills, not the
  control — applying it to control is a category error.
- MAIN (error drills) primary metric = HARNESS (results.json:4-10; plan :36). Main harness
  0.84 → 0.80 < 0.84 < 0.85 = LITERAL BAR INCONCLUSIVE (not FAIL). Strict 0.86 > 0.85.
  Correction: an earlier note wrongly said main was "below 0.85 on strict" — 0.86 > 0.85.
- FAIRNESS: same init/optimizer/seed/steps/eval (stage1.py:239-243), no batch-sequence
  confound. But p_drill=0.5 replaces ~50% of replay (stage1.py:247-250), halving the replay
  that produced control's gain. Main 0.84 vs control 0.86 = 2 words on a 100-word slice;
  curves noisy (main 0.61 at step 750). "Drills worse" is weak; "no measurable gain over
  replay" is defensible.
- VERDICT: control's 0.73→0.86 lift is an OPTIMIZER-STEP effect; error-selection Δharness
  −0.02 (2 words), Δstrict 0 — NO mechanism-specific benefit. Stage 1 NEGATIVE/INCONCLUSIVE
  for the mechanism: not a clean bar-fail, certainly not an achievement. NO Stage 2 — no
  evidence error-selection helps, and running more configs now would be post-hoc gate-moving.
  Accepted student 98cec6c3 protected; no gate widened. Generalization goal unmet after ~12
  avenues. This closes the last "combination" the synthesis proposed.

## Status
Pre-registered before any run so gates cannot move. Stage 1 complete: mechanism FAILS.
Stage 2 NOT run. Accepted student 98cec6c3 protected.
