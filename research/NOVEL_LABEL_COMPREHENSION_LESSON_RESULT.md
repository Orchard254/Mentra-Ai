# One-hop novel-label comprehension lesson — FALSIFIED (2026-11-29)

Preregistration: [`NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md`](NOVEL_LABEL_COMPREHENSION_LESSON_PLAN.md).
Raw output: [`NOVEL_LABEL_COMPREHENSION_EVAL_RESULTS.jsonl`](NOVEL_LABEL_COMPREHENSION_EVAL_RESULTS.jsonl).
Accepted student unchanged: `c91a3c2d…` (file SHA `9595fb7f…e558c`). No promotion.

## Executed recipe

Three seeds × two arms, 900 steps, ~30,940 training rows per seed, 720 one-hop novel-label rows,
full prior rehearsal and 3,000 hold-back rows, vocabulary isolation verified, matched arm
fingerprints and per-candidate provenance checked before evaluation. Exam vocabulary from seed
424242, disjoint from training seed 99001.

## Correct arm

| Seed | Held (≥0.90) | Yes (≥0.95) | No (≥0.95) | `threehop_broken` | Letter Δ | Pass |
|---|---:|---:|---:|---:|---:|---|
| 27182 | 0.6722 | 0.9833 | 0.3611 | 0.6375 | -0.1584 | FAIL |
| 314159 | 0.6917 | 0.5222 | 0.8611 | 1.0000 | -0.1021 | FAIL |
| 271831 | 0.7583 | 0.7056 | 0.8111 | 0.9250 | -0.1240 | FAIL |

`correct_seed_passes = 0/3`. Held accuracy rose above the 0.5556 diagnostic baseline but never
approached the gate. Yes/no recall was unstable across seeds; retention regressed on two seeds.

## Random-label control

| Seed | Held | Pass |
|---|---:|---|
| 27182 | 0.6917 | FAIL |
| 314159 | 0.6611 | FAIL |
| 271831 | 0.8194 | FAIL |

Correct mean held **0.7074** vs control mean **0.7241**; correct beat control on **1/3** seeds.
`correct_supports_mechanism = false`. **Verdict: `FAIL`, `promotion=NOT_PERMITTED`.**

## Interpretation

The one-hop lesson did not create a generalizable novel-label relation, and the correct arm was no
better than the random-label control on mean held accuracy. This repeats the failure signature seen
in the auxiliary and contrastive lessons: no causal gain from the relation supervision, with
retention regression on some seeds. The partial rise from 0.556 to 0.67–0.76 is not a pass and is
not attributed to the intended mechanism because the control arm matched or exceeded it.

No gate was widened, no retry with tuned steps was run, and no evaluation failure was used as
teaching data. The accepted student and its lineage remain intact.
