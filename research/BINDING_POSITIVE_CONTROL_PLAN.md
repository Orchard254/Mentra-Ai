# Preregistered positive-control investigation for the binding activation probe (2026-11-27)

**Status:** preregistered before execution. Read-only on accepted `c91a3c2d…`; no training, no
promotion, no change to the main probe's gates, controls, exposure map or 600-case panel.

## Problem

The main probe returned `INSTRUMENT_INVALID / entity_control_failed`: patching a queried-entity
activation at the residual-stream output of blocks L0–L3 flipped 0 of 80 correct role answers,
while all baselines were correct. This can mean either (a) the patching machinery is sound but the
queried-entity token at those layers does not carry the transferable role/answer information, or
(b) the machinery itself is broken. The main probe cannot distinguish these, so its binding result
must stay uninterpretable until this is resolved.

## Hypothesis

If the hook/position machinery is sound, copying a donor prompt's **final prompt-position**
residual activation (the token immediately before the answer line, after block L3) into a recipient
that would otherwise answer `no` will make it answer the donor's `yes` on nearly all valid pairs.
If the queried-entity patch still fails while this control passes, the failure is a **location**
result, not an instrument failure.

## Method

- Load accepted checkpoint with `expected_sha256`; model.eval(); `@torch.no_grad()`.
- Build minimal pairs from the SHA-verified three-hop TRAIN generator (seed 27182): each passage
  yields a donor row answering `yes` for its true superfamily S and a recipient row answering `no`
  for a different superfamily S2, with identical passage text and subject.
- Prompts use the exact training format with trailing `\n`; parse answers with `parse_yesno`.
- Register a forward hook on `model.blocks[L]` and replace the full residual-stream output at the
  patched token positions with the donor activation captured from the same block.
- Primary intervention: patch the **final prompt token** (index `len(ids)-1` of the BOS-prefixed
  prompt) at **L3** into the recipient.
- Secondary descriptive scans: same final-token patch at L0–L2; queried-subject span patch at
  L0–L3 (reproduces the failed control); passage-token patch as a no-op sanity check.
- Controls: sham (recipient's own activation at the same position), unrelated-passage donor.

## Fixed gates (declared before running)

- Valid pair requires the recipient's **unpatched** answer to be the expected `no`.
- Minimum `N_valid = 60` per layer for any verdict.
- Primary positive control passes only if the patched answer is `yes` on **≥0.90** of valid pairs
  at L3, with sham ≤0.05 and unrelated-donor ≤0.10 flip rates at that layer.
- Malformed patched answers stay in the denominator and count as failures.

## Decision rule

- Primary control passes and queried-subject control fails → patching machinery is sound; the
  queried-entity residual at L0–L3 does not carry a transferable answer signal. The main probe's
  binding result remains uninterpretable, but the next instrument step is a location scan, not a
  rewrite of the intervention.
- Primary control fails with controls passing → the hook/position machinery is invalid; do not
  interpret any activation-interchange result until that is fixed.
- Any control fails or `N_valid < 60` → **INCONCLUSIVE / instrument invalid**, reported as such.

No result is interpreted after seeing it; thresholds are not widened. No learning claim is made.

## Amendment before the second run (2026-11-27)

The first run reached `INSTRUMENT_INVALID`: at L2/L3 both the primary donor (answer `yes`) and the
unrelated donor transferred on 120/120 pairs, while sham stayed at 0.000. The unrelated donor was
built from a `yes` row, so both donors carried the same answer polarity. That control therefore
tested answer-prior transfer, not donor specificity, and could not satisfy its own ≤0.10 gate.

The amended **unrelated donor uses a `no`-answer prompt** (a different passage, queried against a
different superfamily) while the primary donor remains a `yes`-answer prompt. All gates, the minimum
sample, layer range and decision rule are unchanged. The first run's numbers stay recorded and are
not reinterpreted; this is a separate preregistered run of the amended control.
