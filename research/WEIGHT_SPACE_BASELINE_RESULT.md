# Weight-space baseline — selected mapping fails preregistered screen (2026-11-29)

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md).
Raw result: [`WEIGHT_SPACE_BASELINE_EVAL_RESULTS.json`](WEIGHT_SPACE_BASELINE_EVAL_RESULTS.json).
Immutable run: `output/weight-space-baseline/20261129T004056Z-12fcd70d567a/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`); no edit, no training.

## Result

Selected mapping fixed before measurement: `reptile → animal`. Screen: at most 0.55 accuracy on
both trained and held phrasings.

| Category | Trained phrasings | Yes recall | Held phrasings | Yes recall |
|---|---:|---:|---:|---:|
| `mammal → animal` (positive control) | 0.7667 | 0.5333 | 0.6333 | 0.2667 |
| `reptile → animal` (selected) | **0.7000** | 0.4000 | 0.5000 | 0.0000 |
| `fish → animal` (diagnostic) | 0.5000 | 0.0000 | 0.5000 | 0.0000 |
| `insect → animal` (diagnostic) | 0.5000 | 0.0000 | 0.5000 | 0.0000 |

`no`-recall was 1.000 everywhere. Minimum prior-skill score at baseline: 0.9917.
**Screen passed: false.**

## Interpretation

The selected mapping is not a clean "unknown" test case: the untouched student reached 0.700 on
trained phrasings, above the 0.55 screen. Switching to `fish` or `insect` after seeing these numbers
is explicitly forbidden by the preregistration, so no substitute mapping is selected.

The exam format also has a weakness: the known `mammal → animal` mapping reached only 0.633 on held
phrasings, with `no`-recall perfect and `yes`-recall low. The prompt form
`X is a category. Is X in the group?` is not the trained chain form, so the exam measures format
transfer as well as knowledge. That does not explain the selected mapping's 0.700 trained score, but
it means a future baseline should first prove a working positive control.

## Consequence

The preregistered inspection stage is conditional on this screen. It therefore does **not** run,
and no weight edit is attempted. This is a failed instrument screen, not evidence against
weight-space programming itself. A further step requires a new preregistration that either fixes
the exam format with a working positive control or chooses a different capability before measuring
it. No promotion, no gate change, accepted student frozen.
