# Binding capacity diagnostic — RESULT (2026-11-26)

Pre-registered in `BINDING_CAPACITY_PLAN.md`. Scratch continuation of accepted `c91a3c2d…` on a
tiny fixed binding set (2 subjects, 2 chains, 2 phrasings, 16 balanced rows) with full prior
rehearsal, 1200 steps. Accepted checkpoint verified unchanged after the run.

## Result
| Condition | Accuracy |
|---|---:|
| fit on the 16 TRAINING rows | **0.500** |
| fresh rows, SAME strings, reordered facts | **0.500** |

## Branch selection (criteria fixed before running)
- H-generalization (fit high, fresh low): **not met** — fit is chance.
- H-capacity (both low): **selected** — the student cannot even memorize a 16-row, fixed-vocabulary
  subject→chain binding relation under the current optimizer/data regime.
- Both high: not met.

## Why this is decisive and not a harness artifact
- The rows were generated correctly (preflight-style inspection in the script); training used the
  validated lesson harness with full rehearsal and prior retention, identical to accepted lessons.
- The same harness produced 1.000 on closed-set three-hop lessons, so it can fit relations when the
  format is learnable. The failure is specific to **subject→chain binding**.
- Chance on both train and fresh, with the same strings, rules out "needs more data variants":
  the gradient signal itself is not shaping this behavior.
- Consistent with all earlier evidence: subject identity decodable 1.000, equality code 0.877 >
  shuffle, but binding absent; frozen readout train 0.495; tether 0.4375 vs control 0.5125.

## Interpretation
Binding is a **learning-mechanism** gap, not a data-volume, readout, or format gap. Three prior
interventions and this capacity test all converge. Per Rule 6, this is not a machine limitation —
it is the current learning rule (next-token cross-entropy on this format) failing to create the
representation. A genuinely different learning principle is required.

## Decision / next step
Pre-register one such principle with fixed gates, e.g. an auxiliary objective that supervises the
subject→chain relation directly at the relevant positions during the lesson (no new parameters at
inference; change only how weights are updated). Any implementation needs the canonical coverage
contract, unchanged gates, no promotion, and `c91a3c2d…` frozen. No minor format variants.
