# Held-label availability probe — RESULT (2026-11-25)

Pre-registered in `HELD_LABEL_AVAILABILITY_PROBE_PLAN.md` (`0728a7cc`). Read-only on frozen
accepted `c91a3c2d…`; no training, no promotion.

## Method
1080 held-novel-label yes/no minimal pairs (identical passage, only queried superfamily changes).
Ridge probes on last-position activations at every layer via forward hooks. **String-disjoint
split**: probe trained on superfamilies `{zephy, lume, doria, karn}`, tested on `{ossen, vay}`
(709 / 371 rows); 16 label shuffles. Positive control: row-random split over the SAME superfamilies.

## Result
| Layer | held (string-disjoint) | shuffle max | shuffle mean | row-split control |
|---|---:|---:|---:|---:|
| L0 | 0.461 | 0.639 | 0.502 | 0.593 |
| L1 | 0.515 | 0.612 | 0.485 | 0.762 |
| L2 | 0.507 | 0.596 | 0.513 | 0.917 |
| L3 | 0.464 | 0.679 | 0.480 | **1.000** |
| final | 0.456 | 0.687 | 0.480 | **1.000** |

Behavior on the exact same rows: train-probe subset 0.518, held subset 0.493 (chance).

## Verdict (pre-registered criteria)
- **H1 (availability/prior) REJECTED:** no layer has real ≥0.80; real ≤ shuffle max everywhere.
- **H0 (representation) SUPPORTED:** the equality code does not exist for unseen superfamily strings.
- **Probe validity confirmed** by the positive control: at L3/final the same probe reaches 1.000
  when train and test share superfamilies. So the negative is not "the probe cannot read equality" —
  it is that the code is label-specific, exactly like the memorized sight-word pattern in
  `NOVEL_LABEL_COMPOSITION_RESULT.md` and pointer v2 (cognigraph #1158).

## Why this matters (design consequence)
This rules out another read-only selector/readout intervention for this problem: there is no
general information to read out for a new label. The next intervention must **teach a label-invariant
comparison representation**. That is the fresh-label-per-step lesson
(`FRESH_LABEL_COMPOSITION_PLAN.md`), now with an evidence-backed reason and the future-proofing
requirements in `DESIGN_FUTURE_PROOFING.md` (trained byte/merge tokens only, deterministic
generation, fixed length, train/held string disjointness with frequency bound, full coverage
contract, no scorer change).

No gate widened; no promotion; `c91a3c2d…` frozen.
