# Pre-registered: second uncertainty-guided learning loop (2026-11-24, NOT RUN)

Status: **pre-registered, not run.** The objective wants uncertainty used to guide further learning;
only one bounded loop exists (`UNCERTAINTY_LOOP_EVIDENCE.md`). This is the second.

## Design (extend the proven loop, smallest change)
The accepted loop: probe parent on held pool → select the student's OWN wrong answers → train those
rows with full contrast rehearsal → verify gates. Repeat on a DIFFERENT current weakness:
- Probe accepted `c91a3c2d…` on a fresh held pool targeting a skill it currently fails —
  e.g. held-template generalization edge cases, or abstention on unanswerable variants.
- Selection = the student's own errors (uncertainty signal), not teacher choice.
- Train from `c91a3c2d…` via audited new-lesson continuation; full rehearsal + 3000 abstain rows
  (proven anti-regression recipe); fixed gates.

## FIXED gates (pre-registered)
- Target skill ≥0.95 on a sealed exam; all prior skills ≥0.95; term 1.0; letter Δ≤+0.40.
- Source fingerprint records `selection.mechanism = "parent's own wrong answers"` with counts.
- ≥2/3 seeds; canonical promotion with re-verified gates; accepted student protected on fail.
- If the probe finds no material weakness → record that honestly, do not manufacture a lesson.

## Cost
~3 × 39 min ≈ 2 h CPU. Not run yet — first finish the inference-query decision.
