# Positive-control investigation — instrument still invalid (2026-11-27)

Preregistration: [`BINDING_POSITIVE_CONTROL_PLAN.md`](BINDING_POSITIVE_CONTROL_PLAN.md).
Raw output: [`BINDING_POSITIVE_CONTROL_EVAL_RESULTS.json`](BINDING_POSITIVE_CONTROL_EVAL_RESULTS.json).
Frozen accepted student `c91a3c2d…`; read-only, no training, no promotion, no threshold change.

## What was measured

120 minimal pairs from SHA-verified three-hop TRAIN records; each passage has a donor row whose
answer is `yes` for its true superfamily and a recipient row whose answer is `no` for a different
superfamily. Recipient baseline was correct on **120/120** pairs at every layer; 0 malformed answers.

| Layer | Final-position patch (donor `yes`) | Sham | Unrelated donor | Queried-subject patch |
|---|---:|---:|---:|---:|
| L0 | 0/120 (0.000) | 0.000 | 0.000 | 0/120 (0.000) |
| L1 | 24/120 (0.200) | 0.000 | 0.167 | 0/120 (0.000) |
| L2 | 120/120 (1.000) | 0.000 | 1.000 | 0/120 (0.000) |
| L3 | 120/120 (1.000) | 0.000 | 1.000 | 0/120 (0.000) |

## Verdict

`INSTRUMENT_INVALID`, by the preregistered rule: the unrelated-donor control reached 1.000 at
L2/L3 against a ≤0.10 gate. `controls_ok` is False, so the primary positive-control gate is not
validated and **no binding conclusion is drawn**.

## What the numbers do and do not show

- The hook machinery can change behaviour: patching the final prompt-position residual at L2/L3
  makes the recipient answer `yes` on every pair, while the sham patch changes nothing.
- The transferred quantity is **answer polarity, not a donor-specific relation**: the unrelated
  donor (also a `yes` row) transfers at exactly the same rate as the paired donor. A donor whose
  answer were `no` is required to make this control source-specific; the current control cannot
  satisfy its own ≤0.10 gate because both donors carry the same answer.
- Patching the queried-subject token at the residual output of every block (L0–L3) transfers **0/120**
  answers, reproducing the main probe's failed positive control. This is a descriptive instrument
  finding, not evidence that the student lacks a subject→chain representation.

## Integrity and next step

No weights, gates, thresholds, lessons or tokenizer changed; checkpoint SHA re-verified against the
ledger. Full local suite 363 passed; new artifact-free script tests 2 passed.

## Amended source-specific run (preregistered in the plan's amendment)

The unrelated donor was changed to a `no`-answer prompt from a different passage; all gates,
minimums and the decision rule were unchanged. Raw output:
[`BINDING_POSITIVE_CONTROL_EVAL_RESULTS_V2.json`](BINDING_POSITIVE_CONTROL_EVAL_RESULTS_V2.json).

| Layer | Final-position patch (`yes` donor) | Sham | Unrelated donor (`no`) | Queried-subject patch |
|---|---:|---:|---:|---:|
| L0 | 0/120 (0.000) | 0.000 | 0.000 | 0/120 (0.000) |
| L1 | 24/120 (0.200) | 0.000 | 0.000 | 0/120 (0.000) |
| L2 | 120/120 (1.000) | 0.000 | 0.000 | 0/120 (0.000) |
| L3 | 120/120 (1.000) | 0.000 | 0.000 | 0/120 (0.000) |

**Verdict: `QUERIED_ENTITY_SIGNAL_ABSENT_AT_L0_L3`.** The primary control passes at L2/L3 (≥0.90
with 120 valid pairs), sham and the source-specific unrelated control are 0.000, so the hook and
position machinery is validated and donor-specific. The queried-subject residual at the output of
every block still produces 0/120 answer transfers.

This is a **narrow causal-location result**: at the queried-subject token, blocks L0–L3 do not carry
an activation that can transfer the entity's role/answer through this intervention. It does not
prove the relation is absent from the network (other positions, attention paths or the head remain
unmeasured), and it does not retroactively validate the main probe, whose own preregistered positive
control still fails. No learning intervention is justified by this result.
