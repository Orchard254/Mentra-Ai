# M001-R1 evidence-reading vertical slice — local verification

**Date:** 2026-11-15. **Parent:** `feat/m001-active-reading-ledger` (draft PR #139). **Proposed head:** `feat/m001-r1-evidence-retrieval` (stacked). **No model weight update.**

## Purpose
Connect the read-side M001 ledger to grounded question retrieval and an auditable single-command reading session. Do not conflate reading-note overlap with evidence of semantic understanding.

## Demonstrated behavior
- Persistent source texts, temporary notes, source SHA-256 and exact character offsets.
- Closed-book recall queries only compact notes; open-book retrieval is explicitly separate.
- Explicit review identifies one missing word per observation (budget permitting).
- Surface pattern proposals remain provisional; no automatic truth promotion.
- Conservative direct-sentence parsing keeps role ordering, negation and passive reversal separate; quotations, posters' claims, conditionals and unfamiliar questions abstain.
- Cross-document querying reports source claims, denials and conflicts with exact citations; contradictory sources do not produce a definitive answer.
- Added `mentra ask-reading` and `mentra study-reading` commands, without touching native train/evaluate/generate paths.

## Representative cases (synthetic)

| Input | Query | Expected |
|---|---|---|
| `The cow eats grass.` | `Does cow eat grass?` | `source_asserts`, exact supporting span |
| `Grass is eaten by the cow.` | `Does cow eat grass?` | same parsed relation, preserved roles |
| `The cow does not eat grass.` | `Does cow eat grass?` | `source_denies` |
| Two sources disagree about cow/animal | `Is cow an animal?` | `conflicting_source_statements`, abstain |
| `The goat is near an animal poster.` | `Is goat an animal?` | `insufficient_evidence` |
| `The poster says "the goat is an animal".` | `Is goat an animal?` | `insufficient_evidence` |
| `The animal is a type of cow.` | `Is cow an animal?` | `insufficient_evidence` |
| An unfamiliar question | unknown question | `unsupported_question` |

## Local checks
- `PYTHONPATH=.../src pytest -q tests/test_evidence.py tests/test_memory.py tests/test_style_safety.py` → **15 passed** (focused M001-R0+R1 tests; no full repo checkout).
- `python -m compileall` of the local package completed without error; `evidence.py` is under the 400-line source limit.
- Manual SQLite study/ask demo returned source-scoped quotes and abstained on poster-based goat membership.
- The public repo can be read and updated through connected GitHub but `git` checkout remains unavailable from the isolated local container due disabled DNS. Therefore **full Mentra `pytest -q`, architecture, CLI integration, `mentra doctor`, lints, build, and hosted CI are NOT verified**. These remain review/merge blockers.

## Scientific outcome
Engineering integration of explicit observation recall and bounded source retrieval is working. This is **a programmed rule baseline**, not learned reading comprehension, a new neural neuron, autonomous relationship discovery or lifelong learning. No new Academy F2 skills qualified, and no accepted student weights were changed.