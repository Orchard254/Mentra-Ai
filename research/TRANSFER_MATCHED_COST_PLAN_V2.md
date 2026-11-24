# Pre-registered: matched-cost transfer test (2026-11-24, NOT RUN)

Status: **pre-registered, NOT AUTHORIZED to run** — ~22 h CPU; owner review said do not authorize
yet. Records the correct design so a future decision is evidence-based, not improvised.

## Why
`TRANSFER_STAGE1_RESULT.md`: more-prior (2 lessons) held 0.988 vs less-prior (1 lesson) 0.881, but
prior COST was unmatched (2 vs 1 lessons). That is suggestive only. A matched-cost control is the
only way to establish transfer.

## Design (matched total cost)
- **Arm A (prior):** accepted lineage up to `5921b1b0…` (category + two-hop), then new lesson.
- **Arm B (control):** fresh foundation init trained through an IRRELEVANT prior curriculum of
  EQUAL total steps/tokens/data to the accepted lineage's accumulated lessons, same yes/no format
  and answer vocabulary (`yes.`/`no.`) — then the SAME new lesson.
- **Critical control gate:** Arm B must pass a format probe (emits `yes.`/`no.`/`The {noun}.`
  correctly); the earlier invalidated `MATCHED_CONTROL_PLAN.md` failed here (`Student: f`).
- Identical new lesson, data, steps, 3 seeds, frozen disjoint exam for both arms.

## FIXED gates
- New skill: sealed ≥0.95 with yes/no ≥0.95; held/broken ≥0.90; term 1.0.
- Arm A retention: all prior skills ≥0.95, letter Δ≤+0.40.
- **Transfer:** Arm A reaches 95%-of-final accuracy in fewer steps than Arm B on ≥2/3 seeds.
- No promotion; both arms preserved as research.
- Cost ≈22 h CPU. Not run without explicit owner authorization.
