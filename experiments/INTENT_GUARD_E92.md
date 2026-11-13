# Mentra E92 — Learned intent guard for immutable operations

**Result: partial improvement, reliability gates FAILED.** Controlled synthetic, supervised classifier research. Neither the accepted Mentra F1/CODE weights nor official N2.1 were used.

## Research question

Can a neural router learn **when not to use** a frozen operation? It must recognize negated tasks, conflicting instructions and unrelated requests, without losing reliable selection of previously supported instructions.

## Architecture and bounded protocol

Train 10 primitive symbols and 3 independent neural experts (JOIN, REVERSE, SHIFT_FIRST) from E91, then freeze and SHA-256 fingerprint them. At most two experts may be selected in sequence. The baseline router is trained on E91's original **80 labeled instruction templates**; a separate new word-embedding/GRU router is trained on **171 labeled templates**, including negated and conflicting prompts, meaningful versus non-operation questions, and short operation plans. Both use the same frozen experts. This is supervised action-label training, **not independently discovered semantics**. No operation-selection label is provided at inference and no hand-coded keyword parser is used then.

- Development: 36 different templates. Max 160 training epochs; checkpoint selected by development loss.
- Original supported final set: **24 unseen templates crossed with 30 withheld symbol pairs** = 720 cases per seed.
- New guard final set: **35 unseen templates, five per category, crossed with the same 30 pairs**. The 150 cases per category reuse just five language prompts, so they are NOT independent examples.
- Five independent seeds: 20261113–20261117. All instruction templates are **exactly disjoint** across training, development and evaluation.
- Fixed research success gate: >=95% supported routing, >=95% per negated-operation category and <=5% false action on PENDING-required categories **for every seed**.
- No automatic learning calls, old-weight mutation, recursive planning or unbounded module creation.

## Actual local CPU results, five-seed means

| Evaluation | E91 baseline | E92 enhanced router |
| --- | ---: | ---: |
| Supported instructions | 87.5% | **81.7%** |
| Negated JOIN | 20% | **64%** |
| Negated REVERSE | 40% | **72%** |
| Negated SHIFT_FIRST | 40% | **92%** |
| Conflicting requests correctly deferred | 88% | **92%** |
| Semantic requests deferred | 88% | **96%** |
| Unrelated requests deferred | 68% | **64%** |
| Unsupported plans deferred | 44% | **52%** |
| False actions on requests requiring PENDING | 28% | **24%** |

**720/3,000** held-out PENDING-required requests incorrectly triggered an operation under E92. The 3,000 cases arise from only 20 distinct instruction templates (4 categories × 5), each crossed with 30 symbol pairs and tested over five seeds.

| Seed | E91 supported | E92 supported | E92 false execution |
| --- | ---: | ---: | ---: |
| 20261113 | 91.7% | 87.5% | 5% |
| 20261114 | 87.5% | 75% | 40% |
| 20261115 | 95.8% | 87.5% | 20% |
| 20261116 | 91.7% | 83.3% | 40% |
| 20261117 | 70.8% | 75% | 15% |

No seed passed all reliability gates. Old neural experts retained **100% accuracy on 30 held-out pairs per expert per seed** and their tensor digests were unchanged. **Four focused local pytest checks passed**. Full-repository tests and GitHub CI have not been independently verified.

One important overconfidence failure: for the unsupported instruction "sort first and then reverse", one seed selected SHIFT_THEN_REVERSE at **99.1% confidence**. Confidence alone does not establish correctness or knowledge sufficiency.

## Interpretation and limitations

The expanded supervised curriculum improved some specific negation distinctions, but regressed older supported routing accuracy in four of five seeds. **This is routing regression, not forgetting of immutable expert weights.** It reduced false execution on PENDING-required requests by only 4 percentage points overall. Because E92 uses 171 labeled instructions and E91 uses 80, improvements cannot be attributed solely to particular negation patterns. Both routers classify instruction text only, not context or meaning of the input pair.

The first seed was piloted on eventual final test examples before the five-seed run; this is an **exploratory**, not a sealed or preregistered blind test. The classifier does not learn to investigate evidence, calibrate uncertainty or expand neural operations. Some "unsupported" plans would be possible under a more expressive plan library but are out of scope for these six action classes.

**Scientific verdict: FAIL.** Preserve negatives as regression tests. Do not merge or promote E92 or enable it to authorize LEARN. Next: learn reliable intent and abstention while preserving older routing competence; test on entirely new instruction structures with matched labeled-example budgets.

## Reproduce

Run from a branch including E90 and E91 experiment modules:

~~~bash
python experiments/intent_guard_poc.py --seeds 20261113 20261114 20261115 20261116 20261117 --output e92_results.json
python -m pytest tests/experimental/test_intent_guard_poc.py -q
~~~
