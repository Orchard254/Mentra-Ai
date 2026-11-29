# Weight-space read-only inspection — edit not authorized (2026-11-29)

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md),
Read-only inspection stage. Raw artifact: [`WEIGHT_SPACE_INSPECTION_EVAL_RESULTS.json`](WEIGHT_SPACE_INSPECTION_EVAL_RESULTS.json).
Immutable run: `output/weight-space-inspection/20261129T014225Z-7e3594b11af3/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Measured result

| Layer | Verified categories | Chance | Selected category | Chance | Shuffle |
|---|---:|---:|---:|---:|---:|
| L0 | 0.4961 | 0.3333 | 0.6667 | 0.3333 | 0.3197 |
| L1 | 0.4961 | 0.3333 | 0.6667 | 0.3333 | 0.3450 |
| L2 | 0.4961 | 0.3333 | 0.6667 | 0.3333 | 0.3546 |
| L3 | 0.5039 | 0.3333 | 0.6429 | 0.3333 | 0.3449 |

`instrument_ok=false`, `selected_absent=false`, `controls_ok=true`, **`edit_eligible=false`**.

## Interpretation

The readout could not recover the known category→group relation at the 0.90 bar: verified categories
stayed near 0.50. That is consistent with the earlier relation-positive control (0.7989) and the
frozen adapter failure — the internal signal is not readable by this simple probe.

The selected category scored above chance, but the test reused the same development names in probe
training and testing. That permits subject-specific memorization by the readout, so the 0.67 must
not be read as installed knowledge. This is an instrument flaw, not a finding about weights.

## Consequence

The preregistered decision rule is not met, so **no weight edit is attempted**. A further step needs
a new preregistration with a subject-disjoint probe split and, if needed, a capture position chosen
by a working positive control. No promotion, no gate change, accepted student frozen.
