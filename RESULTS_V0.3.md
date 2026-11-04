# Mentra AI V0.3 — Bounded Teacher–Student Experiment

## What this release proves

The V0.2 254,592-parameter student can be taught to answer two kinds of questions about short sentences. A **local deterministic teacher** measures validation accuracy, selects the weakest skill, teaches from training-only examples, and checks skill retention before promoting weights.

**A large-LLM teacher has not yet been called.** An optional provider-compatible teacher-planning interface is included but not live-tested. This is a bounded teaching experiment, not autonomous intelligence or generalized reasoning.

## Reproducible setup

- Input: V0.2 student checkpoint. Byte-level tokenizer, context window 64.
- Skills: answer `Who?` and `Action?` from a short sentence.
- Data: 8 actors × 12 actions = **96 source sentences**; **72 train / 12 validation / 12 test**; seed 1327. Each sentence supplies both skills. No identical source sentence crosses splits; actors, vocabulary and grammar templates are shared.
- Teacher: local planner chooses lowest validation exact-match score.
- Training: up to five cycles of 120 steps, batch 16, AdamW, learning rate 0.0005, seed 42, CPU (2 threads).
- Rehearsal: 10% original V0.2 language; if a prior skill has reached 75%, 40% prior-skill examples; rest is the teacher-selected skill.
- Promotion: average skill validation accuracy must improve; no previously mastered skill may drop by more than 10 percentage points; held-out V0.2 language *validation* loss may rise by at most 0.2.
- Final QA test was run **only after checkpoint selection**.

## Measured results

| Measurement | Initial | Selected checkpoint |
|---|---:|---:|
| `Who?` validation exact-match | 0/12 | 12/12 |
| `Action?` validation exact-match | 0/12 | 12/12 |
| `Who?` final held-out test | Not used for selection | **12/12 (100%)** |
| `Action?` final held-out test | Not used for selection | **11/12 (91.7%)** |
| V0.2 language validation next-byte loss | 0.21873 | 0.27972 |
| Accepted learning cycles | — | 2 |
| Automated tests | — | 20 passed |

Actual held-out predictions from the selected student:

```text
The student reads the book.
Who? The student

The farmer carries the basket.
Action? carries the basket
```

## An important failure

Our first trial learned `Who?` well, then learned `Action?` but **forgot `Who?`**. We introduced replay of previously learned QA skills and a checkpoint acceptance gate. The revised run achieved perfect validation accuracy on both skills and passed the narrow final test.

## Limitations

- Only 12 held-out source sentences per skill and a highly restricted shared grammar; these percentages do not establish robust out-of-distribution transfer.
- Language validation loss increased by about 0.061; rehearsal did not eliminate all interference.
- The verified teacher is deterministic, not a live LLM. The remote planner is only mocked in automated tests.
- No equal-compute fixed-curriculum baseline: **no evidence yet that adaptive instruction outperforms ordinary training**.
- The controller chooses from two predefined skills; arbitrary new capabilities are not supported yet.

## Next scientific gate

Compare adaptive training with a fixed curriculum using matched compute; create a fresh evaluation set with genuinely different sentence constructions; then carefully test a high-capacity LLM planner with bounded costs and restricted inputs.
