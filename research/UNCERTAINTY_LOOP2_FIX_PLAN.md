# Uncertainty loop 2 — rehearsal fix (2026-11-25, pre-registered, NOT RUN)

Status: **diagnosed from seed 27182** (running loop shows target 1.0 but three-hop retention 0.744).
Per Rule 6, this is a fixable cause, not a machine limit.

## Cause (verified in uncertainty_loop2.py)
The rehearsal mix has category training rows (`build_category_rows`) but **NO three-hop training
rows** — `build_3hop_rows` appears only in the retention exam (line 98). So training on the 57
selected broken-chain errors gives zero rehearsal to the three-hop skill, and it decays 1.0 → 0.744.
This is the same class of error the proven recipe already solved: every accepted skill must be
rehearsed when teaching a new one.

## Fix (smallest, evidence-supported)
Add three-hop rehearsal rows to the mix:
`build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', seed, count=1500)` — plus keep the existing
category rows, 3000 abstain, and all prior rehearsal. Everything else unchanged (same gates, same
parent `c91a3c2d…`, 3 seeds, no promotion).

## FIXED gates (unchanged from UNCERTAINTY_LOOP2_PLAN.md)
- target (broken-chain) ≥0.95; ALL prior skills ≥0.95 (including three-hop — the regression point);
  term 1.0; letter Δ≤+0.40; ≥2/3 seeds. Canonical promotion only with re-verified gates; no
  promotion from research. Accepted student protected on fail.

## Next
After the current (flawed) loop finishes and is recorded, fix the rehearsal line and re-run under
the same fixed gates. If all pass → a second demonstrated uncertainty loop with full retention.
If not → record negative, keep `c91a3c2d…`. No gate widening.

## Coverage limitation (noted before scoring; not a gate change)
The script's retention exams cover only `threehop` and `abstain`. Per
`docs/engineering/TRAINING_METHODOLOGY.md` §1, a verdict is **bounded**: passing these two does not
prove that every accepted skill survived. Before any general claim, run
`scripts/diagnose_checkpoint.py` (full battery) on the resulting checkpoint. Record the bounded
verdict even if the script's fixed gates pass.
