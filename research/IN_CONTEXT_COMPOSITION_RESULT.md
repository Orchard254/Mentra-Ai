# In-context relation acquisition + compositional query — FALSIFIED (2026-11-25)

Status: **negative result.** Pre-registered in `IN_CONTEXT_COMPOSITION_PLAN.md` (`5b15182e`),
run read-only on frozen `c91a3c2d…` (verified SHA in `load`). No training, no selector, no
adapter, no promotion.

## Method
144 rows: 8 nonce entities × 3 seeds × 2 fact orders × 3 queries (yes / no / null).
Novel category labels (`wren, thorn, vane, lint, moss, fern`) and novel superfamily labels
(`aerial, damp, gloss, brine, ember, hollow`) — none appear in the curriculum. Passage states two
relations (with a distractor); question requires composing the relevant one; the null removes it.
Greedy `sample()`, ≤10 new tokens. Raw rows: `in_context_results.json`.

## Result (fixed gates from the plan)
| | n | acc | yes-recall | no-recall |
|---|---|---|---|---|
| all | 144 | 0.618 | 0.292 | 0.781 |
| seed 27182 | 48 | 0.604 | 0.375 | 0.719 |
| seed 16180 | 48 | 0.604 | 0.125 | 0.844 |
| seed 43219 | 48 | 0.646 | 0.375 | 0.781 |

Null-control yes-rate: **0.125** (gate ≤0.38 — passed; the student does avoid answering when the
needed fact is absent).

## Verdict
- Compositional accuracy gate ≥0.95 on all seeds: **FAILED decisively** (≈0.60). Yes-recall is
  near-collapse (0.125–0.375); the student defaults to "no" even when the stated relation supports
  "yes".
- The one gate that passed — abstaining on the null — shows the failure is not general brokenness:
  the student detects missing evidence but cannot reliably compose a *novel* stated relation into
  the answer. With curriculum labels this same skill scores 1.00 (`THREE_HOP_V1_RESULT.md`), so the
  breakdown is specifically in transferring the composition to unseen labels.
- Combined with the earlier negatives, the picture is consistent and sharpened: the student
  generalizes closed-set verification over familiar labels, but (a) cannot retrieve unstated
  relations from weights and (b) cannot compose newly stated relations with unseen labels.

## Decision
- Do not widen gates or reframe as success. No promotion. `c91a3c2d…` frozen, adapter separate.
- A genuine advance will require **changing how it learns** (a lesson that teaches relation
  recall / novel-label composition with held-out-label exams), not another read-only interface.
  Any such lesson must be pre-registered with fixed gates before running.
