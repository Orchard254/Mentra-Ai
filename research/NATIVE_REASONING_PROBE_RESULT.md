# Native-reasoning span selection — FALSIFIED (2026-11-25, pre-registered gates)

Status: **negative result.** Mechanism pre-registered in `NATIVE_REASONING_SELECTION_PLAN.md`;
run read-only on the frozen accepted student `c91a3c2d…` (verified file/weights SHA via `load`).
No training, no parameters, no promotion.

## Design correction applied before testing (Rule 2)
The plan assumed the student could answer a superfamily question from its own generalized
knowledge. Inspection of the accepted lessons showed this premise is doubtful: the category
lesson verifies only **stated** category facts (`blik is a young cat. Is blik a young cat? → yes.`),
and superfamily links appear only as **stated** facts in the three-hop passage. The probe was
therefore designed to test exactly that distinction rather than assume it.

## Method
90 balanced minimal pairs (30/seed × 3 seeds, 15 nonce words), each with a correct (`yes`) and a
wrong (`no`) superfamily. Two conditions, identical question:
- **unstated:** `w is a parent. Is w in the SF group?` — superfamily link never given.
- **stated:** `w is a parent. The parent is in the TRUE_SF group. Is w in the SF group?`
Greedy `sample()`, max 10 new tokens; answer read from first word. Scratch script at
`C:\Users\orcha\AppData\Local\Temp\opencode\native_reasoning_probe.py`; raw rows in
`native_reasoning_results.json`.

## Result (fixed gates from the plan)
| condition | seed 27182 | seed 16180 | seed 43219 | yes-recall | no-recall |
|---|---|---|---|---|---|
| stated (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **unstated** | 0.567 | 0.467 | 0.467 | 0.133 / 0.067 / 0.000 | 1.000 / 0.867 / 0.933 |

Overall: unstated **0.500** (chance), stated **1.000**.

## Verdict
- Selection gate ≥0.95 on all seeds with unstated knowledge: **FAILED decisively.**
- Null: unstated behaviour is an almost-always-"no" shortcut (yes-recall 0–0.133), not a
  partial relation. The stated control at 1.000 proves the student and probe are healthy; the
  failure is specifically in retrieving an unstated category→superfamily link.
- Therefore "use the student's own native relational decision to select a span from an unmarked
  passage" is **not supported**. The student integrates facts present in the passage; it does
  not answer from unstated learned relations in this format. This is consistent with the earlier
  decisive failure of the learned-query lookup (`RELATION_VS_LOOKUP_RESULT.md`) but is a distinct,
  cleaner falsification (no learned selector involved).

## Decision
- Do **not** build a selector or adapter around this mechanism; do not widen gates or reframe the
  numbers as success. Keep `c91a3c2d…` frozen and the adapter separate.
- General knowledge-driven answering remains **unestablished**. Next step must be a genuinely
  different mechanism or a training change that teaches retrieval of unstated relations,
  pre-registered before running.
