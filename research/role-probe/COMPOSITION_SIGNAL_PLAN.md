# Training-time composition signal — pre-registered (2026-11-21)

Status: **pre-registered, not started**. This is the next genuinely different mechanism
after eight avenues failed (data arms, byte-decomp, staged curriculum, pointer, head/size,
tokenizer, scale, decoding — see CAPACITY_TEST_RESULT.md).

## Evidence that motivates a TRAINING-TIME signal (not inference)
- N=100k scratch: teacher-forced 0.96 vs greedy 0.81 (strict) — knowledge present,
  generation selection fails. Decoding rules (no-repeat, penalties, EOS-bias, even
  embedding subtraction) all failed or hurt → not an inference fix.
- Error taxonomy (19 strict errors): 14 repetition-attractor incl. lag-2 copies
  (`nbtntb→nntbbb`), 5 substitutions, 0 EOS-timing.
- Conclusion: the model never learned to RECOVER from its own wrong prefix, and can't
  distinguish the correct byte at a position given a self-generated (drifted) context.
  This is exposure bias — a training-distribution problem.

## The signal (smallest change): scheduled sampling + prefix-recovery
At answer positions, instead of always teacher-forcing the gold prefix:
1. **Scheduled sampling**: with probability p (schedule 0→0.5 over training), feed the
   model's OWN previously-generated token (detached) as context for the next position,
   so it learns to predict correctly under its own errors.
2. **Prefix-recovery contrast**: when the generated prefix diverges from gold, present
   the drifted context and supervise the correct next byte (teach recovery), plus the
   gold-context example (don't lose the correct path).
This is a LOSS/TRAINING-SIGNAL change on the same parameters — no new params, no
architecture, no tokenizer change. Implemented via a runtime wrapper/option that defaults
OFF (existing lessons byte-identical); the fingerprinted source files are NOT edited
(use the same fingerprint-safe wrapper pattern as byte_decomposition_lesson.py, or an
opt-in field added in a non-hashed module).

## TWO-STAGE decision (prove the idea before the expensive run)
### Stage 1 — cheap scratch discriminator (READ-ONLY, temp dir)
Train the N=100k scratch setup with the new signal; compare GREEDY held exact to the
recorded 0.81 baseline on the SAME 100 held words. PASS = held exact ≥0.90 (a clear
jump toward the gate). FAIL = ≤0.85 → the signal doesn't close the gap; record negative
and design another signal. Do NOT proceed to Stage 2 on a FAIL.

### Stage 2 — in-lineage curriculum (only if Stage 1 PASS)
From accepted parent `98cec6c3…`, fresh AdamW, 15% replay, full rehearsal, fixed gates:
| Gate | Bar |
|---|---|
| natural_novel (novel_exam.py, official exam, both directions) | ≥0.95 |
| every existing guard (verify, patient, abstain, passages, facts, construction, paragraph, transformations, word classes, roles, greetings, cue-free, G1–G4) | each ≥0.95 |
| termination | 1.0 every exam |
| retention | inside +0.40 |
| lineage | exact parent, accepted student protected |

## Governance
Owner granted full authorization for improvements; engineering safety still applies:
fingerprint-safe implementation, accepted student protected, gates fixed before runs,
negatives preserved. If both stages fail, record the honest ceiling and stop guessing.

## Stage 1 FINAL verdict (2026-11-22): FAIL — do NOT run Stage 2
Baseline sanity HELD (0.73 greedy / 0.952 tf at N=50k, reproduces the fidelity-verified
sweep exactly; fixed 100-word slice identical across signals; threads=2 held constant).
| signal | greedy held exact | tf |
|---|---:|---:|
| BASELINE | 0.73 | 0.952 |
| SCHEDULED SAMPLING (p 0→0.5) | 0.56 | 0.959 |
| PREFIX RECOVERY (SS + drift recovery) | 0.42 | 0.904 |
Pre-registered PASS bar was ≥0.90 AND >baseline+0.05. Best new signal 0.56 is BELOW
baseline (−0.17). So the exposure-bias training signals do NOT close the gap — they
slow learning (tf stays high, greedy/train fall) and leave the repetition-attractor
errors intact (baseline 25/27 errors, SS 32/44, PR 46/58 are repetition). Caveat: SS was
still climbing at step 1500 (0.06→0.56) — longer training untested, but it did not meet
the bar. DECISION: Stage 2 in-lineage curriculum NOT run (premise falsified). Record the
honest ceiling. Accepted student 98cec6c3 protected; no gate widened. Artifacts: temp
byte_cap_schedsamp/{REPORT.md,result_*.json,state_*.pt}. This closes the last mechanism
the decoding agent proposed; generalization remains unmet after ~10 distinct avenues.

## Stage 1 partial result (2026-11-22) — scheduled sampling FAILS
Baseline sanity held (baseline N=50k peak held exact 0.86, final 0.73, tf 0.95 —
reproduces the recorded regime). SCHEDULED SAMPLING (ss, N=50k, 1500 steps): peak held
exact **0.56**, final 0.56, tf 0.96 — WORSE than baseline (0.86 peak). So feeding the
model's own generated tokens during training does NOT close the exposure-bias gap; it
degrades composition. Pre-registered bar was ≥0.90 — ss nowhere near → FAIL for ss.
Prefix-recovery (pr) signal still running; agent will report. If pr also <0.90, Stage 1
FAILS overall → do NOT run the in-lineage curriculum; record honest ceiling for this
signal. Accepted student 98cec6c3 protected.

## Status
Pre-registered before any run so gates cannot move. Stage 1 about to run.
