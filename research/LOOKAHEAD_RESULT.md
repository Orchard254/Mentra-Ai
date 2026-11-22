# Multi-byte lookahead auxiliary supervision — Stage 1 RESULT (2026-11-22)

Status: **FINAL VERDICT: robustness FAILS — NO Stage 2, honest ceiling.** Multi-seed 500-word
re-test (aux_robust.py, 6 runs complete): baseline finals [0.770, 0.378, 0.504], aux finals
[0.966, 0.572, 0.744] for seeds [4321, 777, 999]. Pre-registered PASS = min(aux)≥0.85 AND
all(aux>baseline): FALSE (min aux 0.572). The 0.96 was a seed-4321 fluctuation on a 100-word
slice. Aux beats baseline in ALL 3 seeds — a real, consistent DIRECTIONAL effect (the aux
objective does help) — but never clears 0.85 except on the lucky seed; 1500 steps may be too
few (seed999 aux peaked 0.826@1250). Per the FIXED bar Stage 1 FAILS → no in-lineage run;
do not rationalize by extending training/gates post-hoc. Earlier review also retracted the
layerwise "persistence confirmation" (probe was on TRAIN words, no shuffle control,
self-supervised target) — see CORRECTIONS. Accepted 98cec6c3 protected; no gate widened.
Generalization remains unmet after ~13 avenues. This closes the last mechanism.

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

## CORRECTIONS after mandatory review (2026-11-22)
- **RETRACTED:** "layerwise probe confirms persistence" — verify_aux.py fit on train_w[:2000]
  and scored train_w[1500:2000] (TRAIN words), not held words as claimed. No shuffle control,
  and the aux loss supervises the exact state→offset-2 the probe reads (near-tautological).
  `lstsq` on 1500×4097 is underdetermined. The layerwise numbers are NOT independent evidence
  and the owner's persistence hypothesis is NOT confirmed by them.
- **NOT A BUG but over-claimed:** la_stage1.py evaluate() calls batched_exact_match twice with
  identical args, so "harness==strict" is identical by construction, not corroboration. The
  greedy metric itself is clean (byte_prompt ends newline, EOS handled, held disjoint from
  train via make_data assertion) — no byte_v1-style inflation.
- **CONFIRMED concern:** single seed (4321), 100-word slice (0.01/word), non-monotonic curves
  (baseline peaked 0.86@1250 then 0.73; aux0.3 0.80@1250→0.96@1500; aux0.1 collapsed 0.36).
  A lone final-point 0.96 may be a fluctuation/checkpoint-selection artifact.
- **REVIEWER ERROR corrected:** reviewer claimed fingerprint is over weights not source. FALSE —
  verified by inspect: engine_fingerprint() (training/language.py) hashes source bytes of
  training/language.py, data/documents.py, modeling/language.py, tokenization/bpe.py; it is
  weights_digest() (artifacts/language.py) that hashes weights. Editing training source DOES
  break recovery — the Stage 2 fingerprint-safe risk is real.
- **REQUIRED before Stage 2:** ≥3 seeds + larger held set (aux≥0.85 stably, no baseline
  checkpoint-selection win), independent strict metric + per-word samples, and a valid
  layerwise probe on held words WITH shuffle control; concrete fingerprint-safe design with
  aux params excluded from checkpoint. Until then this is an unconfirmed scratch signal.

## Robustness re-test IN PROGRESS (multi-seed, 500-word held set)
Reviewer demanded ≥3 seeds + larger held set. Running aux_robust.py (6 runs, seed 4321/777/999
× baseline/aux0.3, 500-word held). Partial (sh_2027e006c001KYeAqDbFQOyCII):
- seed 4321: baseline final 0.77 (peak 0.894), aux final **0.966** (peak 0.966) — aux wins
  on both final and peak (note: baseline peak 0.894 > 0.85, so checkpoint-selection matters).
- seed 777: baseline final 0.378 — baseline is highly seed-unstable.
Awaiting aux0.3 seed777 + both seed999 runs. PASS requires aux≥0.85 stably across seeds AND
aux>baseline final. Note: earlier 100-word 0.96 was on a small slice; 500-word is decisive.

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
