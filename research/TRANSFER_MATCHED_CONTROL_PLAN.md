# Pre-registered matched-control transfer test (2026-11-24)

Status: **pre-registered design, NOT RUN.** Track A: "test whether learned knowledge transfers."
Accepted student `c91a3c2d…` protected; no promotion; ~6 h CPU if approved. This design corrects the
earlier invalidated `research/positive-transfer/MATCHED_CONTROL_PLAN.md` (its control emitted the
wrong format, `Student: f` instead of `The {noun}.`), which is why no transfer claim exists.

## Question
Does the accepted student's prior learning make acquiring a NEW closed-set skill FASTER than a
matched control that learned an equal amount of irrelevant material of the same format?

## Arms (matched total cost)
- **Arm A (prior):** accepted student `c91a3c2d…` (lineage through category/two-hop/three-hop).
- **Arm B (control):** fresh foundation init trained through an equal-cost IRRELEVANT-prior
  curriculum — same yes/no format, same answer vocabulary (`yes.`/`no.`), same number of steps and
  tokens as the accepted lineage's accumulated lessons, but facts about unrelated surface content.
  The control must pass a format check before use: it emits `The {noun}.`/`yes.`/`no.` correctly on
  a simple probe (the earlier design failed here — this is the gate that was missing).
- Both arms then receive the IDENTICAL new lesson (four-hop closed-set chain continuation), same
  data, same steps, same 3 seeds {27182, 16180, 43219}, same frozen disjoint exam.

## FIXED gates (pre-registered)
- New skill: sealed exact ≥0.95 with yes/no recall ≥0.95; held/broken ≥0.90; termination 1.0.
- Retention: all prior skills ≥0.95 on Arm A; letter Δ ≤ +0.40.
- **Transfer criterion:** Arm A reaches 95% of final new-skill accuracy in FEWER training steps than
  Arm B on ≥2 of 3 paired seeds, with matched total example/step cost. Report both acquisition
  curves; no claim if only final accuracy differs.
- No promotion. Both arms' checkpoints preserved as research evidence.

## Why this is the valid control
- Equal total cost (steps/tokens/data), equal format and answer vocabulary, identical new lesson —
  so any acquisition-speed difference is attributable to the CONTENT of prior learning, not to
  practice with the format or extra exposure.
- Falsifier: Arm A not faster on ≥2/3 seeds → no transfer, recorded negative (consistent with
  archive V0.45 NEGATIVE_TRANSFER_CONFIRMED and V0.46-a2 INCONCLUSIVE_PRETRAIN).

## Cost
Control curriculum ~11,900 steps + new lesson ~2800 steps × 3 seeds × 2 arms ≈ 6 h CPU.
No hosted CI. Only run on approval; accepted student untouched.
