# Multi-byte lookahead auxiliary supervision — Stage 1 RESULT (2026-11-22)

Status: **Stage 1 PASS (scratch, deterministic). NO in-lineage run yet** — mandatory
independent review + user notification required before any expensive CPU.

## Confirmed measurements (verify_aux.py, temp/lookahead_aux)
Re-verified deterministic greedy on the SAME fixed 100-word held slice:
- baseline: held_exact **0.730**, tf 0.952 (sanity OK, reproduces recorded baseline)
- **aux0.3: held_exact 0.960, tf 1.000** — clears the pre-registered ≥0.85 bar decisively.
- aux0.1 (weaker λ): 0.36 — collapsed; the effect is λ-sensitive and real, not universal.

## Mechanism verification — layerwise information survival (the discussion's hypothesis)
Offset-2 (multi-byte plan) linear probe at each layer's final-position activation, fit on
2000 disjoint TRAIN words, scored on held words. Chance 1/26 = 0.038:
| Layer | baseline | aux0.3 |
|---|---:|---:|
| L0 | 0.222 | 0.320 |
| L1 | 0.296 | 0.742 |
| L2 | 0.252 | 0.722 |
| L3 | 0.208 | 0.998 |
| final | 0.208 | 0.998 |

This CONFIRMS the owner-shared discussion's hypothesis: in the baseline the plan is present
early but DECAYS across layers (0.296→0.208), so the final state cannot read the correct
future byte — residual connections preserve a path but do not prevent dilution/distortion.
The auxiliary loss makes the plan PERSIST and strengthen through the layers (0.998 at
L3/final), which is why greedy readout jumps to 0.96. This unifies persistence (information
survival), coordination, and selection into one measured mechanism.

## What the aux mechanism is
During training only, an auxiliary CE from each answer-position hidden state (gradient flows
through all blocks) to the byte at offset +2. At inference NO aux head is used — plain greedy
via the tied head. So it is a train-time objective that reshapes representations, not an
inference hack. (Note: aux head has parameters, but only in scratch Stage 1; Stage 2 must
implement the objective in a fingerprint-safe wrapper with no promoted-model params.)

## Scope / honesty
- Scratch foundation model, isolated byte-emission task, random strings. NOT the accepted
  student, NOT natural novel nouns, NOT role exams. No capability claim for Mentra yet.
- The 0.96 must survive Stage 2: in-lineage curriculum from 98cec6c3, full rehearsal,
  fixed gates (novel_exam.py ≥0.95, all guards ≥0.95, term 1.0, retention +0.40, exact
  lineage), with a fingerprint-safe aux implementation.

## MANDATORY before any expensive run
1. Independent review of Stage 1 (sanity, no leakage, aux-only-at-train, λ sensitivity,
   layerwise probe validity) — not yet done.
2. Notify the user. No Stage 2 until review is clean and user is informed.
Accepted student `98cec6c3…` protected throughout. No gate widened.
