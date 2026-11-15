# Fresh full-shape V2 Academy pilot — learning occurred, rule transfer failed

2026-11-16. One fresh experimental lineage, owner-authorized. This is not a
continuation of the unavailable accepted V2 checkpoint. No old checkpoint,
tokenizer, acceptance record or historical experiment was changed.

## Observed results

| Measure | Before | After 300 updates |
| --- | ---: | ---: |
| Exact terminated TRAIN answers | 0/30 | 30/30 |
| Exact public diagnostic answers | 0/32 | 9/32 |
| Both queries correct per diagnostic mapping | 0/16 | 0/16 |
| Terminated diagnostic outputs | 0/32 | 32/32 |

The preregistered development criteria **failed**. No promotion occurred.
The candidate is retained for diagnosis, not accepted as a competent student.
There are no old learned skills in this fresh first lesson, so retention and
multi-grade continual learning are **not yet tested**.

The student used the fixed 12,194,688-parameter V2 architecture and its separate,
fresh, frozen 4,096-token tokenizer. TRAIN loss fell from 8.163347 at the first
update to approximately 0.0013 at update 300. Native weights changed and the
model learned to emit terminated answers, including correct responses for every
taught example. This is real task-example learning, not proof of the reusable rule.

Diagnostic accuracy exceeded the strongest single constant answer for these
items (2/32 = 6.25%), but that does **not** establish query-dependent lookup:
only 4/16 query pairs elicited different responses, and none were both correct.
The 32 rows are correlated interventions on eight public source mappings,
not 32 independently sampled or sealed examination problems.

### Raw output examples

| Prompt | Target | Native continuation |
| --- | --- | --- |
| Map uv0=red0, wy0=blue0. Output for uv0? | red0 | green |
| Map uv0=red0, wy0=blue0. Output for wy0? | blue0 | green |
| Map uv0=blue0, wy0=red0. Output for uv0? | blue0 | green |
| Map uv1=red1, wy1=blue1. Output for uv1? | red1 | blue1 |
| Map uv1=blue1, wy1=red1. Output for wy1? | red1 | blue1 |

All 62 before/after TRAIN/diagnostic responses per scoring phase, their token IDs
and the full loss curve are preserved locally in
`runs/fresh-academy-v2/report.json` and `before.json`. These ignored artifacts and
checkpoint binaries are not included in Git.

## What is and is not isolated

This result rules out **zero neural updates** and **inability to fit these taught
answers within this budget**. Successful termination also narrows the earlier
response-readiness problem for this specific lesson.

It does **not** prove that Transformers cannot learn lookup, that the model has
no input dependence, or that a particular new architectural mechanism is missing.
General reading, variable binding, novel-key transfer and copying all remain
potential bottlenecks; this single experiment does not separate their causes.

TRAIN inspection identifies a concrete teaching weakness: **24/30 examples** use
`axN=redN, bzN=blueN`, with even indices queried on ax and odd indices queried on
bz. All 24 permit a key-prefix shortcut and a suffix association without learning
the mapping relation. The pack includes one useful value-swapped oak/soil pair,
but it is only two examples. Additional repetitions of the same restricted data
would not distinguish the true operation from these shortcuts.

**Next bounded hypothesis:** paired, balanced variations derived only from
verified TRAIN mappings can teach query selection and value reassignment. Teach
both keys under both value assignments, vary ordering, and retain the original
TRAIN inventory. Keep public diagnostic answers out of gradients. Compare with
matched-budget repeated-original teaching before attributing improvement to the
variation. Freeze the tokenizer and shape, preserve the fresh initial checkpoint,
declare whether remediation starts from that root or the failed candidate, and
account for all teaching/rehearsal costs.

That follow-up has **not been executed**. A successful public diagnostic follow-up
would still require a fresh, untouched confirmation set and a second-lesson
retention test before treating the learner as ready for remaining grades.

## Costs and artifact identities

- CPU only, Windows, Python 3.14.7, Torch 2.15.0+cpu.
- 300 optimizer updates, batch 8: 2,400 example presentations.
- 8,061 answer/EOS labels; 90,025 input tokens.
- Training-loop wall time: approximately 164.7 seconds. This excludes tokenizer
  fitting, before/after generation, checkpoint writes, test execution and authoring.
- No paid compute, Colab, teacher API or hosted-CI execution.
- Initial checkpoint SHA-256:
  `5cf9fe3f77254c6a016b9589ab0aeb64465f21bba57c4d627bdabee9ef9a4468`.
- Candidate checkpoint SHA-256:
  `2b4e449bd36b896ee31765eff6f1a13c7d0f25f181831c23e56c78f629ae00ca`.
- Initial weight digest:
  `66fc9eb98ae4cc16c1698d24c0be6034735be3a45ee70122c01b6fbe70e2d81f`.
- Candidate weight digest:
  `6344c1f710d826b2b5c2edb6b3640b2823a33ea02070c85539de9638d1609641`.
- New tokenizer logical digest:
  `f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad`.

Full local verification: **337 passed, 3 CUDA skips**. These tests support the
engineering implementation, not a learning or grade-completion claim.
