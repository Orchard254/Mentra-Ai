# Novel-label comprehension vs emission — measured (2026-11-29)

Preregistration: [`NOVEL_LABEL_BOTTLENECK_PLAN.md`](NOVEL_LABEL_BOTTLENECK_PLAN.md).
Raw result: [`NOVEL_LABEL_BOTTLENECK_EVAL_RESULTS.json`](NOVEL_LABEL_BOTTLENECK_EVAL_RESULTS.json).
Immutable run: `output/novel-label-bottleneck/20261129T094412Z-06f1bb256308/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`); no training or edit.

## Result

| Condition | Cases | Exact | Yes recall | No recall |
|---|---:|---:|---:|---:|
| Trained-label forced choice | 240 | **1.0000** | 1.0000 | 1.0000 |
| Novel-label forced choice | 360 | 0.5556 | 0.1833 | 0.9278 |
| Novel-label shuffle control | 360 | 0.4444 | 0.0722 | 0.8167 |
| Novel-label emission | 60 | **0.0000** | — | — |

Exam valid: `trained_forced = 1.000 ≥ 0.90`.

## Interpretation

The exam works, so the failures are informative.

- **Comprehension is weak, not absent.** Novel forced choice is 0.5556 against a 0.4444 shuffle
  control — a small gap of 0.1112. Yes-recall is 0.1833 while no-recall is 0.9278: the student
  mostly answers "no" and only rarely accepts a novel label. This is the same answer bias seen in
  the binding failures.
- **Emission is absent.** All 60 novel-label emission attempts scored 0.000, producing trained
  words (`no.`, `yes.`, `building.`, `ing.`) instead of the novel string. Earlier work localized this
  to the tied output head: never-trained token IDs cannot be emitted. Fixing that would require an
  architecture change, which is not authorized.

## Bottleneck selected for the next lesson

**Comprehension of novel labels**, not emission. With trained `yes`/`no` answer tokens the student
still barely separates a true novel label from a shuffled one, so a teaching-policy change can
target that gap without touching the architecture. Emission remains a separate, documented boundary.

A bounded lesson is preregistered in `NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md`. It is a design
only: no training run is authorized by this result.
