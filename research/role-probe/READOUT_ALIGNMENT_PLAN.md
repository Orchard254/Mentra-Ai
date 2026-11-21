# Readout-alignment auxiliary loss — pre-registered, not started

## Evidence chain (all read-only, no weight changes)

1. Unseen-noun role selection plateaus at 85–88% across four data/method arms;
   all rejected below the 95% gate (`NOVEL_TOKEN_OUTCOMES.md`,
   `COPY_MECHANISM.md`).
2. Residual failures are single byte-BPE token substitutions; the correct token
   is absent from top-5.
3. Not an embedding-magnitude problem: `||e_correct||` 1.935 > `||e_winner||` 1.831.
4. A readout-alignment problem: `cos(h, e_correct)` 0.168 < `cos(h, e_winner)` 0.241
   — the final hidden state does not point at the correct token.
5. Not an attention problem: attention-to-source is high and equal for successes
   and failures (layer 3: 0.619 vs 0.562). The source is located; it is not read
   out into the tied head.

## Hypothesis (falsifiable)

Adding a small auxiliary loss that pulls the final hidden state at answer
positions toward the correct answer-token embedding — on top of the standard
answer-masked cross-entropy — will align the readout so unseen-byte-pair answers
enter the top-1. This shapes the SAME weights (no new parameters: the embedding
is already the tied head), so it is lineage-compatible and loads the accepted
checkpoint strictly.

## Mechanism (smallest change)

- Modify the training loop only (no modeling/tokenizer/config change, no new
  parameters, no new module): at answer positions, add
  `L_aux = λ * (1 - cos(final_hidden, embedding[target_token]))`.
- `λ` is fixed in `plan.json` before the run; default small (e.g. 0.1).
- Everything else identical to the accepted lesson pipeline: frozen 4096 BPE,
  foundation profile, fresh AdamW from the exact accepted parent, 15% replay,
  full rehearsal, isolated output dir, ledger gating.
- The auxiliary loss uses only curriculum answer keys (no exam data, no teacher).

## Gates (fixed before any run)

| Check | Bar |
|---|---:|
| Unseen-noun role selection, held-out composed nouns | ≥ 95% |
| Patient / capital / plural if in scope | ≥ 95% |
| All accepted skills (verify, patient, abstain, passages, facts, construction, paragraph, transformations, word classes, greetings, cue-free, G1–G4) | each ≥ 95% |
| Termination | 1.0 |
| Retention | inside +0.40 |
| Native update, exact parent lineage, accepted student protected | required |

## Decision rule

- Pass → promote via ledger with recorded mechanism; re-run the cos(h,e) and
  attention probes to confirm the mechanism actually moved (not just accuracy).
- Role stays low but guards hold → the readout limitation is not fixable by
  representation alignment alone; record negative, keep accepted student.
- Guards degrade / retention > +0.40 → reduce λ or reject; never widen the gate.

## Status

Not started. Pre-registered before implementation so gates cannot move after
results. Owner has granted full authorization for improvements; engineering
safety (lineage, retention, honest measurement, negatives preserved) still holds.
