# Exam calibration — F1 selected (2026-11-29)

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md).
Raw artifact: [`WEIGHT_SPACE_CALIBRATION_EVAL_RESULTS.json`](WEIGHT_SPACE_CALIBRATION_EVAL_RESULTS.json).
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Fixed-set outcome

| Form | Control held | Control trained | Diagnostics max | Eligible |
|---|---:|---:|---:|---|
| F1 | **0.9000** | 0.9667 | 0.5000 | **yes** |
| F2 | 0.5667 | 0.5333 | 0.5000 | no |
| F3 | 0.8667 | 0.7000 | 0.5000 | no |
| F4 | 1.0000 | 1.0000 | 0.9667 | no — states the answer |

F1 is the only form clearing the ≥0.90 positive-control bar while keeping both diagnostics ≤0.55.
Tie-break was not needed. The fixed mapping `reptile → animal` scored 0.500 on both phrase sets
under F1, so it is a clean unknown under a working exam.

## Why the earlier baseline was wrong

The original baseline used a mismatched question phrasing: statement "classified as" with question
"Is X in the group?". F1's held variant keeps the question in the same phrasing family as the
statement. That alone raised the known control from 0.633 to 0.900. No model or weight changed.

## Consequence

F1 is now fixed into the baseline script before the mapping is remeasured. The selected mapping is
unchanged; no diagnostic category is substituted. The read-only inspection stage remains
conditional on the new baseline screen.
