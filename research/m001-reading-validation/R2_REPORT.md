# M001-R2 second-pass pattern rationale — implementation evidence

Date: 2026-11-15. Research stage E139 closed; **this is a product engineering increment** stacked after PR #140 (R1) and PR #139 (R0).

## What changed

A read-only, bounded `PatternComparator` revisits the stored source observations **after ingestion**, compares candidate pairs, and explains the reason a pair may share a pattern. Output reasons: contradiction, same supported-grammar source claim, reversed participant roles, shared relation and object, shared relation and subject, distinct relations for same subject/object, or lexical overlap without interpreted relationship. Every example carries exact source ID, purpose, observation ID, character span, SHA-256, original quotation, and `provisional_not_truth`. The first pass selects attention candidates from provisional notes; the second pass revisits original wording only for those selected pairs. Pairs with no shared temporary-note tokens are not investigated; this can miss meaningful paraphrases and is a measured limitation. No observed sentence is merged or promoted to an accepted fact; no student weights change.

The CLI will expose `mentra compare-reading --db <file> [--source id] [--limit N]`; `mentra study-reading --compare` will optionally run the same second pass after its first-pass temporary note and review steps. The parser is deliberately limited to the supported small synthetic grammar of R1. Shared tokens alone never establish meaning.

## Local evidence

- Python 3.13 CPU; `PYTHONPATH=/mnt/data/mentra_m001_r2_local/src pytest -q /mnt/data/mentra_m001_r2_local/tests` → **34 passed**, exit 0. This includes all 23 existing isolated R1 safety tests plus eleven new R2 comparison tests.
- `python -m compileall -q <local-src> <local-tests>` → PASS.
- The new `src/mentra/memory/patterns.py` is 148 physical lines, below the 400-line repo contract.
- Deterministic cross-source demonstration (9 observations) produced 6 provisional pair comparisons selected through temporary-note overlap: contradiction **1**, same known-form claim **1**, reversed roles **1**, shared relation+object **2**, lexical-only overlap **1**. Two test queries: `Does cow eat grass?` → **conflicting_source_statements**, `Is goat an animal?` → **insufficient_evidence**. Full unfiltered demo output is in `DEMO.json`.
- SQLite opened in `mode=ro` for this second pass; tests prove it does not write proposals, that changing temporary notes changes which source pairs are investigated, and that a missing/corrupt temporary note fails closed.
- Deliberate scale cap: 250 input observations and 40 returned examples by default, preserving the total counts if examples are truncated. Bounded pair comparison is **O(n²)** and not appropriate for large libraries.
- Source integrity checks compare the saved document SHA256 and exact observation character span before any comparison; injected corruptions fail closed.

## What this does NOT prove

- The semantic labels above are **programmed grammatical interpretations**, not automatically learned word meanings, semantic relations or language understanding.
- A `same_source_claim` pair can involve two independent-looking or correlated sources; this is **not a truth or independence claim**.
- This is not a substitute for Mentra Academy F1/F2 skill progression, accepted checkpoint lineage, neural weight retention or independent held-out capability exams.
- SHA stored alongside the passage in SQLite detects partial corruption, not adversarial synchronized modification of both content and digest.
- Full installed project `pytest -q`, `mentra doctor`, architecture tests, package build, Python 3.11 matrix and independent review have **not** run in this disconnected local environment. GitHub Actions is unusable due to exhausted credits. No paid CI/GPU required or attempted.

## Acceptance and rollback

Keep the stacked R2 PR draft pending a full local checked-out repo test run and the independent review required by `AGENTS.md` / G00. Original model and tokenizer code and accepted student checkpoint remain unchanged. Reverting this branch removes `patterns.py`, CLI option and manifest registration without changing parent R1/R0 branches.
