# Uncertainty loop 2 — partial result, run stopped (2026-11-25)

The first loop run was stopped after ~96 min wall (CPU 9749s) with only seed 27182 complete. Its
exam battery (many single-row `detailed_exam` calls) made each seed ~1h — too slow for a 3-seed
gate under the CPU budget. Rule 3: stop a wasteful path, keep the evidence, fix the design.

## Seed 27182 (complete, honest)
- target (broken-chain, from the student's own 57 errors): 1.000 — the targeted skill was fixed.
- three-hop retention: 0.744 — REGRESSION below the 0.95 gate.
- abstention: 0.983; letter delta +0.035.
- **passed = False** (three-hop retention failure).

## Cause (diagnosed in UNCERTAINTY_LOOP2_FIX_PLAN.md)
The rehearsal had category rows but NO three-hop training rows — `build_3hop_rows` appeared only in
the retention exam. Teaching the selected errors with zero three-hop rehearsal caused the decay.
Fixable design fault, not a machine limit (Rule 6).

## Decision
- No promotion, no gate widening; accepted `c91a3c2d…` frozen.
- Apply the pre-registered fix (add 1500 three-hop rehearsal rows) and re-run under the same fixed
  gates, with a cheaper batched exam so 3 seeds finish in reasonable time.
- The partial run is preserved as evidence (not deleted); seeds 2-3 were not produced.
