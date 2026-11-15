# ADR 0009 — Connect M001 reading observations to native neural rehearsal

Status: **draft, research-only**, 2026-11-15. Depends on draft R0–R2 reading PRs and on the binding Academy learning contract. No accepted weights or curriculum prerequisites change.

## Decision

Introduce one `training/reading.py` adapter in the existing registered training domain. It reads immutable source-verified observations from a local M001 SQLite ledger, constructs a self-supervised missing-word exercise using temporary notes and original sentence spans, and performs actual answer-only gradient updates in the **original native** `MentraLM` causal Transformer. It makes no relation labels, category IDs or facts available to the optimizer.

Expose `mentra reading-train --research-only ...` as an explicit **scratch-candidate-only** development command. Refuse source-split duplication, document hash/span tampering, missing notes, empty/nonempty output reuse, no-update conditions and any run lacking the explicit research-only flag. Preserve candidate state outside Git. No new model family, no external LLM, no remote teacher, and **no accepted F1 parent checkpoint loaded**.

This does **not** meet the binding Academy requirement to teach the *same accepted student* sequentially; such a product connection is blocked until the actual trusted F1 binary is available and F1-retention exams can be run. Do not change `training.trainer` exact-resume integrity checks or claim official graduation from a scratch smoke test.

## Findings and tradeoffs

Native learner trained with reproducible weight changes and 100% heldout familiar-template completion in two seeds, but cheap lexical retrieval also scored 100%; both neural seeds scored 0% on changed expressions vs lexical retrieval's 100% on this small synthetic vocabulary. Permuting familiar notes did not hurt. Programmed exercise generation may yield a valid trainable objective without establishing learned reasoning. See `research/m001-reading-validation/R3_REPORT.md` and frozen control plan.

## Rollback and safety

Revert the stacked R3 branch (training module, registry, CLI and tests/docs) without modifying R0/R1/R2 observation stores, model architecture, F1 state or accepted archives. Block merges until full package tests, G00 repository protection and independent review are available without paid CI.
