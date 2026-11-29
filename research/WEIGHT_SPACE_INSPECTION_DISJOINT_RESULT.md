# Subject-disjoint inspection — edit gate not met (2026-11-29)

> **SUPERSEDED / CLAIM WITHDRAWN (2026-11-29 review).** The labels in this inspection were the
> superfamily words written in the question (`Is X in the animal group?`). A readout at the final
> prompt token could therefore decode the question's own word instead of the subject's category
> relationship. The reported 0.9884 / 1.000 decodability is **contaminated by lexical leakage** and
> must not be used as evidence that Mentra represents `reptile → animal`. Subject-disjoint splits
> and shuffle controls do not remove this leak. The edit stop stands for a different reason: the
> instrument is invalid. A corrected design is preregistered in
> `WEIGHT_SPACE_PROGRAMMING_PLAN.md` and awaits review; no experiment is authorized by it.

Preregistration: [`WEIGHT_SPACE_PROGRAMMING_PLAN.md`](WEIGHT_SPACE_PROGRAMMING_PLAN.md),
Subject-disjoint inspection. Raw artifact: [`WEIGHT_SPACE_INSPECTION_DISJOINT_EVAL_RESULTS.json`](WEIGHT_SPACE_INSPECTION_DISJOINT_EVAL_RESULTS.json).
Immutable run: `output/weight-space-inspection-disjoint/20261129T020239Z-b8dad2993de5/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Result

Capture position was selected on a disjoint validation half before the final measurement: **last
prompt token, block L1**, validation control accuracy **1.000**. Readout trained on 18 `TRAIN_NONCE`
subjects, validated on 12 disjoint `TRAIN_NONCE` subjects, evaluated on 15 unseen `DEV_NONCE`
subjects.

| Readout target | Accuracy | Chance | Cases | Shuffle |
|---|---:|---:|---:|---:|
| Verified category→group | 0.9884 | 0.3333 | 258 | 0.3120 |
| Selected `reptile → animal` | **1.0000** | 0.3333 | 42 | — |

`instrument_ok=true`, `controls_ok=true`, **`selected_absent=false`**, **`edit_eligible=false`**.

## Interpretation

The instrument now works: a known mapping is decodable at 0.988 with shuffle at 0.312. The selected
mapping is also fully decodable at the same position, despite the untouched student scoring 0.500
on the behavioral F1 exam. The information is present in the hidden state but is not being used to
produce the answer.

That is a decodability result, not behavioral knowledge and not evidence of a dedicated circuit.
It also invalidates the premise of edit program E1: there is no missing representation to install,
so E1 is **not executed**. A weight edit aimed at inserting the mapping would not address the
observed gap between representation and answer.

## Consequence

No weight edit, no training, no promotion; accepted student frozen. The result is preserved as a
positive instrument finding with a negative edit decision. A further step requires a new
preregistered causal test of whether this decodable signal influences the answer under ordinary
inference, with the calibrated F1 contrast and unchanged gates.
