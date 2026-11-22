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

## Status
Part 1 about to run (saved models, no training). Part 2 follows.
