# Weight-space baseline with calibrated exam — screen passed (2026-11-29)

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md), Exam
correction and F1 outcome sections. Raw result: [`WEIGHT_SPACE_BASELINE_F1_EVAL_RESULTS.json`](WEIGHT_SPACE_BASELINE_F1_EVAL_RESULTS.json).
Immutable run: `output/weight-space-baseline/20261129T012154Z-71cbd0ee7a3f/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`); no edit, no training.

## Result

Exam form **F1**, fixed before this run after calibration. Mapping `reptile → animal`, fixed before
all measurement. Chance screen: ≤0.55 on both phrase sets.

| Category | Trained phrasings | Held phrasings |
|---|---:|---:|
| `mammal → animal` (positive control) | 0.9667 | 0.9000 |
| `reptile → animal` (selected) | **0.5000** | **0.5000** |
| `fish`/`insect` (diagnostics) | 0.5333 / 0.5000 | 0.5000 / 0.3667 |

Prior-skill minimum: **0.9917**. **Screen passed: true.** The selected mapping is a clean unknown
under a working exam: yes-recall 0.000 on both phrase sets, while the known control reaches 0.900
held with yes-recall 0.800.

## Consequence

The preregistered read-only inspection stage is now unlocked. It will locate where verified
category→superfamily information is decodable and whether that representation transfers to the
selected category — before any weight-edit program is considered. No weight edit is authorized by
this result.
