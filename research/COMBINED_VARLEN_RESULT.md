# Combined selector+readout — VARIABLE LENGTH + default-inference controls (2026-11-24)

Adds the review's missing controls to `SELECTOR_READOUT_COMBINED_RESULT.md`. Scratch, frozen base
`c91a3c2d…`, verified readout adapter, no promotion.

## Result (per seed)
| Seed | held exact | by length {3,4,5,6} | shuffled null | const-position | default inference stable |
|---|---:|---|---:|---:|---|
| 4321 | 1.000 | 1.0 / 1.0 / 1.0 / 1.0 | 0.005 | 0.230 | yes |
| 777 | 1.000 | 1.0 / 1.0 / 1.0 / 1.0 | 0.015 | 0.365 | yes |
| 999 | 1.000 | 1.0 / 1.0 / 1.0 / 1.0 | 0.005 | 0.265 | yes |

## Honest gate reading
- **Substantive gates PASS**: held exact 1.0 at EVERY variable length; shuffled null 0.005–0.015
  (content-based, not positional); default inference unchanged.
- **"ALL PASS" flag was False** only because seed 777's constant-position value (0.365) exceeded the
  pre-registered 0.30 heuristic. Investigation: the base rate of targets at position 0 is seed-
  dependent (0.245 / 0.290 / 0.230 for the three seeds) — for seed 777 it is 0.290, so 0.365 is only
  modestly above chance, while the shuffled null (0.015) is the real control and is far below.
- Per the rules, I do NOT widen or retune the 0.30 gate after seeing results. Recorded honestly: the
  fixed 0.30 threshold was a flawed control for a variable-position design; the correct control is
  "constant-position ≈ measured base rate" and "shuffled ≪ held". A future pre-registration must
  use those; this run's substantive result stands but its ALL-PASS flag stays False.

## What stands / does not
Demonstrated in scratch with full controls: content-based retrieval + readout emits a cued unfamiliar
word of variable length (3–6 tokens) from an unmarked passage; default inference unchanged; shuffled
null near zero. Not integrated into inference, not choosing what to answer, not reasoning. A
milestone, not the goal. Accepted student `c91a3c2d…` and adapter remain separate.
