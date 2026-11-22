# Lookahead follow-up diagnostics — pre-registered (2026-11-22)

Status: **pre-registered, about to run**. Owner approved ("Okay your call"). These are the
two cheap read-only parts of the proposal, gating any expensive in-lineage run.

## Part 1 — valid layerwise information-survival probe
Fixes the retracted probe (which was scored on TRAIN words, no shuffle control, self-supervised target).
- Models: saved scratch `la_baseline.pt` and `la_aux0.3.pt` (no training).
- Data: disjoint split from `sweep_one.make_data(50000, 5000, seed=4321)`. Probe FIT on
  `train_w[:2000]`; probe TEST on `held_w[200:700]` — genuinely HELD words, and disjoint from
  the 100-word greedy-eval slice `held_w[:100]`.
- Activation: final-position hidden state at each of blocks 0-3 and final norm, via forward
  hooks (prompt-only forward, no answer teacher-forcing).
- Target: byte at answer offset +2. Random strings are a-z, so restrict to the 26 letter
  classes (ids 101-126) — a stable, low-dimensional probe (avoids the earlier underdetermined
  4096-way lstsq). Fit closed-form least squares with small ridge, score held top-1 vs chance 1/26.
- Shuffle control: shuffle FIT targets across 16 fixed seeds, refit, score TEST; real accuracy
  must exceed all shuffled replicates.
- REPORT: per-layer held accuracy for baseline and aux0.3, plus shuffle ranges. This answers
  the owner's persistence question (does the plan decay across layers?) with a valid probe.
- PRE-REGISTERED READING: baseline shows decay (early > final) AND aux0.3 shows higher final
  persistence with control passing → persistence hypothesis supported. Otherwise record honestly.

## Part 2 — properly-powered lookahead scaling test
- Scratch foundation, fixed 500-word held slice, λ ∈ {0.3, 0.5}, steps 3000, seeds {4321,777,999},
  with matched baselines. (λ=0.1 already collapsed; 5000 steps added only if 3000 is borderline.)
- FIXED BAR (unchanged from the failed test): `min(aux_final) >= 0.85` AND all(aux > baseline).
  No post-hoc gate widening, no checkpoint-selection cherry-picking (report both final and peak).
- If PASS: mandatory independent review + notify owner BEFORE any in-lineage curriculum from
  98cec6c3 under fixed gates (novel_exam.py >=95%, all guards, term 1.0, retention +0.40,
  exact lineage, fingerprint-safe aux excluded from checkpoint).
- If FAIL: formally record the emission ceiling for this architecture and the honest scope
  refinement (reusable closed-set generalization already demonstrated) — no in-lineage run.

## Governance
Read-only scratch; repo/checkpoint/ledger/src untouched. Accepted student 98cec6c3 protected.
Gates fixed before runs. Negatives preserved.

## Part 1 RESULT (valid probe, 2026-11-22): persistence hypothesis CONFIRMED
layerwise_valid.py: FIT=TRAIN(2000 words), TEST=HELD(500 words, disjoint from greedy-eval
slice). 26-class letter probe, ridge, shuffle control 16 seeds. Chance 1/26=0.0385;
shuffle ~0.037-0.066 everywhere (control passes; real ≫ shuffle at every layer).
| Layer | baseline held | aux0.3 held |
|---|---:|---:|
| L0 | 0.250 | 0.288 |
| L1 | 0.256 | 0.740 |
| L2 | 0.260 | 0.728 |
| L3 | 0.216 | 1.000 |
| final | 0.168 | 1.000 |
Baseline DECAYS (0.256→0.168) — plan diluted/distorted across layers, exactly the owner's
hypothesis (residual path preserves a route but not accessibility). Aux0.3 makes it persist
and strengthen to 1.000. This is a VALID, shuffle-controlled, held-word confirmation — unlike
the earlier retracted probe. It establishes the mechanism but NOT a capability gain (scratch,
and the multi-seed robustness of greedy accuracy still failed the 0.85 bar).

## Part 2 IN PROGRESS (3000 steps, 3 seeds, λ 0/0.3/0.5, 500-word held)
Running (sh_20324d955001mibfjQnA1o6e6o, PID 16660), 2/9 configs done:
- seed 4321: baseline final 0.836 (peak 0.894), aux0.3 final **0.988** (peak 0.994) — aux far ahead at the longer budget.
More steps lifted both vs the 1500-step test; need seeds 777/999 and λ0.5 before judging the
FIXED bar (min(aux)>=0.85 AND all(aux>baseline)). No conclusion until all 9 complete.

## Status
Part 1 COMPLETE (mechanism confirmed). Part 2 running — decides whether aux clears 0.85
robustly across seeds; then mandatory review + owner notify before any in-lineage run.
