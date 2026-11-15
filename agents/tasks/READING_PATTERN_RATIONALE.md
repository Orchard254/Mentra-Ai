# M001-R2 — Second-pass pattern rationale (implementation contract)

Date: 2026-11-15. **Engineering build task, NOT a new E-series experiment or Academy promotion.** Stacked on M001-R1 PR #140, which itself depends on R0 PR #139.

## Goal
After the first pass saves raw observations and temporary notes, implement a **read-only second comparison pass**. It compares observed sentences and explains **specific, observable reasons** two observations might relate: identical supported-form relation, contradiction, shared relation+object, shared relation+subject, reversed roles, different relations, or merely overlapping words. It MUST never merge observations or infer a new fact from lexical overlap.

## Inputs / outputs
- Input: the existing local SQLite evidence store and optional one-source filter. No external web or pretrained teacher.
- Output: source-cited comparison examples plus type counts; exact source/span/hash/observation ID of both sides; every candidate labeled `provisional_not_truth`, with clear interpreter-method and syntactic coverage limits.
- No new accepted neural checkpoint or cross-lesson training; preserve F1 weights and existing read/recall/ask commands.
- Fixed memory safety: inspect raw source hash and exact observation span on every considered record before any answer; stop on tampering rather than suppressing conflicting items.
- Cap observations at 250 and examples at 40 by default; never silently hide counts when truncating examples.
- No automatic persistent neuron creation or fact merging. Same asserted claim from two documents is *repeat occurrence*, not independent external verification.
- Punctuation, quotations, hearsay, role reversal, mixed polarity and unsupported grammar remain distinct.

## Tests before adoption
1. Same relationship under active/passive forms: same_claim.
2. Cow/goat both eat grass: shared_relation_object, **not** same entity.
3. Cow eats vs cow does-not-eat: contradiction.
4. Cow eats goat vs goat eats cow: reversed_roles (not equivalence).
5. Cow is animal vs goat near an animal poster: not semantic category transfer; may be lexical_overlap_uninterpreted.
6. Question, quotation and speculation: never same_claim, clearly uninterpreted.
7. Source tamper: fail closed.
8. Scale limit and example cap, deterministic ordering and read-only SQLite (no new proposals).
9. Existing R1 tests and original architecture contract preserved.

## Release constraints
Run focused `pytest`/compileall on local reconstructed subset. Inspect live GitHub tree/registry against 16-domain architecture; exact source blob of original Transformer and tokenizer unchanged. The full installed repository suite, `mentra doctor`, independent review and protected main are separate gates, *not* substitutes for non-functioning Actions credits. Keep staged PR in draft until qualified.
