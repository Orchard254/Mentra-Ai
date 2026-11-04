# Mentra V0.4c — independent lexical/syntax robustness audit

**Decision: no model promotion.** The strongest result is a failure: all available students scored zero on unfamiliar actors and unfamiliar actions.

## Protocol

An assistant-authored, deterministic **diagnostic** suite of 96 candidate questions, with 24 questions per category: original template control, unseen actors, unseen actions and changed sentence structure. Every category contains 12 "Who?" and 12 "Action?" prompts. The model's 64-byte context window excludes four action examples from the syntax-change category, so the eligible total is 92 prompts.

Evaluate, without training, three available checkpoints: official V0.3, fixed-curriculum V0.4b, and adaptive-curriculum V0.4b. The same prompts and answer matching are used for all. Report exact denominators.

## Results: correct / eligible

| Test | Official V0.3 | Fixed V0.4b | Adaptive V0.4b |
|---|---:|---:|---:|
| Original Who? + Action? | 23/24 | 24/24 | 24/24 |
| **Extract a novel actor** ("Who?") | **0/12** | **0/12** | **0/12** |
| Familiar action with novel actor ("Action?") | 10/12 | 12/12 | 10/12 |
| Familiar actor with novel action ("Who?") | 12/12 | 12/12 | 12/12 |
| **Extract a novel action** ("Action?") | **0/12** | **0/12** | **0/12** |
| New sentence structure, Who? | 5/12 | 7/12 | 5/12 |
| New sentence structure, Action? | 3/8 | 8/8 | 8/8 |

**Interpretation:** The models use familiar tokens and formats effectively but do not extract previously unseen actor/action content. Weakness suggests reliance on lexical memorization or a restricted learned output vocabulary rather than reliable span copying.

This does *not* establish which mechanism caused the failure. Testing attention, token-level copying tasks, input length, data diversity and model capacity separately would distinguish hypotheses.

## Next teacher recommendation

Teach **copying answer spans from the provided context**, not a larger generic corpus. Begin with a tiny synthetic training objective that varies the names and actions, and evaluate on completely different withheld names/actions and changed sentences. Retain official V0.3 performance as a regression gate. Before promoting a student, create a *new untouched* test set; this diagnostic suite is now known to the development team.

## Reproduction

Run from the repository root after creating the V0.3 and both V0.4b checkpoints:

~~~bash
python -m pytest -q
python -m mentra.compare_curricula
python -m mentra.robustness_audit --output reports/robustness_v0.4c.json
~~~

Local verification in the full local workspace: **33 automated tests passed** (including 4 tests from the separate V0.4a research branch). This branch contains **29 tests** from main + V0.4b + V0.4c. The audit performs zero training updates.

## Limitations

Only a dozen underlying source combinations per condition, shared template and word inventory in some cases, one trained seed per strategy, and short 64-byte context. This is diagnostic, not proof of general-purpose reasoning, nor evidence that a teaching strategy is best.
