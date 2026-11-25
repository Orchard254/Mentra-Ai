# Broken-chain error analysis on the counterbalanced checkpoint (2026-11-25)

Read-only on `output/complete-recipe-counterbalanced/seed-27182/step-00002800.pt`
(weights `b08fff99197f…`). 480 broken rows, greedy `sample()`. No training, no promotion.

## Accuracy by (true answer, query position, fact order)
| True answer | Queried group | Fact order | Accuracy |
|---|---|---|---:|
| no | first mentioned | distractor last (order 1) | **0.742** |
| no | second mentioned | true last (order 0) | **0.108** |
| yes | first mentioned | true first (order 0) | **0.333** |
| yes | second mentioned | true last (order 1) | **0.917** |

Overall ≈0.525 (matches the exam's 0.5125).

## Diagnosis: pure recency, no subject-to-chain binding
The model answers `yes` almost exactly when the queried superfamily is the **last one mentioned**:
- order 1 (true chain last): yes-on-second 0.917, no-on-first 0.742 — good.
- order 0 (distractor last): yes-on-first 0.333, no-on-second 0.108 — collapsed.

Counterbalancing removed the *fixed* shortcut but the model simply adopted "last mentioned = yes",
which yields ~chance overall. It never bound the query to the **subject's own** chain. The earlier
28.96% was the same strategy with a fixed order (systematically inverted); 51.25% is the same
strategy under balanced order.

## What this means for the objective
- The comparison skill is now real and generalizes (held gates 0.925 / 0.9281 pass; the earlier
  fallback probe on the previous checkpoint found a partial equality code above shuffle).
- The remaining gap is specifically **relational binding**: selecting which of two stated chains
  belongs to the subject. This is the "connect a subject to its own chain" capability identified in
  the review — not a label-comparison problem, and not a retention problem.
- No gate was passed on this run overall; nothing promoted; `c91a3c2d…` frozen.

## Next intervention to pre-register (not started)
A binding task, not more label variety: two subjects with two competing chains in the same passage,
with balanced queries about each subject against both groups, so recency and mere mention cannot
solve it. Fixed gates unchanged; require explicit rationale and owner approval before any run.
Architecture changes still require owner direction.
