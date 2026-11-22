# Multi-byte lookahead auxiliary supervision — pre-registered (2026-11-22)

Status: **pre-registered, not started**. Motivated by the coordination probe's
pre-registered SUPPORTS verdict (research/COORDINATION_DISCRIMINATOR.md): a distributed
multi-byte plan is decodable from the pre-generation state (offset-2 0.20 vs 1/26 chance),
yet greedy drifts at 36/2344 positions and scores only 0.73–0.83. The plan exists but is not
strongly enough routed into the head's choice.

## Hypothesis (falsifiable, distinct from the 12 failed avenues)
Adding an AUXILIARY loss that supervises the final hidden state at each answer position to
predict bytes at offsets +1, +2 (the multi-byte PLAN the probe found) will strengthen that
plan in the readout basis and reduce greedy drift — improving greedy held exact where
byte-decomposition (target encoding), head-untying, decoding, scheduling, and error-selected
drills all failed. This is a TRAINING OBJECTIVE change on scratch weights; the gradient must
flow through the transformer blocks (unlike the earlier retracted detach-bugged aux loss).

## TWO-STAGE decision (prove first, then in-lineage)
### Stage 1 — cheap scratch discriminator (READ-ONLY, temp dir, FOREGROUND execution)
Reuse the fidelity-verified harness (sweep_one/fastops/capacity_test) for data + metric so
numbers are comparable to the recorded 0.73 baseline.
1. BASELINE sanity: N=50000 scratch foundation, 1500 steps, threads=2, seed 4321, fixed
   100-word held slice — MUST reproduce greedy held exact ~0.73 (harness metric). If not,
   setup is broken; fix before comparing.
2. AUX-LOOKAHEAD arm: same model/data/steps, but add an auxiliary CE from the final hidden
   state h_t (NON-detached, gradient flows through blocks) via a small linear readout to the
   byte at offset +1 and +2 (teacher-forced gold future bytes). Weight λ fixed (try 0.1/0.3).
   At inference NO auxiliary head is used — plain greedy — so it's a representation change.
3. Compare GREEDY held exact on the SAME fixed slice. FIXED BAR: PASS iff aux arm ≥0.85
   (clear jump over 0.73) AND baseline sanity held. FAIL ≤0.80 → record negative, no Stage 2.
4. Also re-measure the offset-2 lookahead probe on the aux model: the mechanism should move
   (probe accuracy rises) — a mechanism check, not just an accuracy check.

### Stage 2 — in-lineage curriculum (only on clean PASS + independent review + user notify)
From accepted parent `98cec6c3…`, fresh AdamW, 15% replay, full rehearsal, FINGERPRINT-SAFE
implementation (do NOT edit hashed src files; use a script-level training wrapper or add the
aux objective in a non-hashed module), fixed gates: novel_exam.py ≥0.95, every guard ≥0.95,
termination 1.0, retention inside +0.40, exact parent lineage, accepted student protected.

## Governance
Owner granted full authorization; engineering safety holds: fingerprint-safe, accepted
student protected, gates fixed before runs, negatives preserved, mandatory independent review
before any expensive CPU. No new parameters at inference (aux head is train-only), no
architecture/tokenizer/expansion change to the promoted student.

## Operational lesson applied
Run ALL Stage 1 stages in the FOREGROUND with long timeouts (detached/Tee-Object capture
failed repeatedly last turn). Write JSON artifacts at each stage.

## Status
Pre-registered before any run so gates cannot move. Stage 1 about to run in foreground.
