# Pre-registered readout adapter integration check (2026-11-24)

Status: **pre-registered, about to run.** Depends on frozen-base result (all 3 seeds pass). This is a
verification/integration check, NOT a promotion; accepted student `c91a3c2d…` stays the ledger
student and its checkpoint file stays byte-identical.

## Design (smallest change, Rule 3)
- Base model/checkpoint UNCHANGED (strict schema preserved): `state['model']`, weights digest,
  file SHA all identical to the accepted `c91a3c2d…` checkpoint.
- Readout tensors stored as a separate adapter artifact `output/readout-adapter/readout.pt` with an
  explicit schema, parent weights SHA, tokenizer SHA, and length.
- Inference wrapper (`scripts/readout_inference.py`): if prompt carries the opt-in `COPY ` cue, run
  the neural readout to emit the marked source token IDs; otherwise delegate to the project's
  unchanged `mentra.inference.language.sample()`. The cue selects a pathway, it does not hardcode an
  answer — all emitted tokens come from the neural readout over source positions.

## FIXED gates (pre-registered, before running)
| Gate | Threshold |
|---|---|
| Base checkpoint file SHA & weights digest | identical to accepted `c91a3c2d…` |
| Default inference (no COPY cue) on accepted-skill prompts | byte-identical to `sample()` output |
| Novel-word copy via adapter, sealed exam (held token IDs) | exact ≥0.95; per-token ≥0.95 |
| Constant-position control | <0.20 |
| Termination via adapter | 1.000 |
| Lineage | no ledger write; adapter references parent weights SHA |

## Decision rule
- ALL pass → the adapter is a verified, reversible capability add-on. Record as research artifact;
  do NOT promote into ledger or change `sample()` without a separate owner decision. Report honestly:
  this copies a marked span; it does not compose novel sentences. Milestone ≠ goal.
- Any gate fails → keep base untouched, record negative, fix the design (no gate widening).
