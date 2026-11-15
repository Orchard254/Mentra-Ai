# ADR 0008 — Read-only, source-traceable second-pass pattern rationale

Status: **draft**, pending reviewer and local full-repository verification (2026-11-15).
Contract: `agents/tasks/READING_PATTERN_RATIONALE.md`. Earlier read-side ADRs: 0006 (observation ledger) and 0007 (conservative source-evidence parser).

## Decision
Extend the **existing** active `memory` domain with one narrowly responsible `patterns.py`, plus `tests/unit/test_pattern_comparison.py` and a CLI integration test. The module compares accumulated observation pairs *only after they have been stored*, using current supported syntactic forms and lexical comparisons, and produces provisional, source-cited reasons:

- Same interpreted source claim, including selected active/passive rephrasings, **not independently verified truth**.
- Contradictory polarity; keep both claims, never select by majority.
- Reversed roles; never assume equivalent relation.
- Shared relation/object with different subjects; suggests potentially relevant similarity, never entity identity.
- Shared relation/subject with different objects; does not infer transitive or category facts.
- Different relations for the same pair; do not merge.
- Shared lexical tokens with no supported interpretation; no semantic assertion.

No new top-level Python module, new permanent model architecture, or additional trained weights. The repository's fixed Transformer and byte tokenizer stay identical. This is an **engineered learning scaffold**, not independently learned relational semantics.

## Safety and boundedness
- Use SQLite `mode=ro`. No candidate or accepted fact is written, and source excerpts are not modified.
- Validate each document's SHA256 and each selected observation's exact original character span **before pairwise output**; tampered records raise explicit exceptions.
- Limit to 250 observations (default) and 40 examples (default); preserve untruncated aggregate counts and show truncation state. Pairwise cost is O(n²), not appropriate for large libraries until indexed.
- Distinguish source occurrence from independent confirmation. Two sources stating the same sentence are not two proofs, even if their source IDs differ.
- Keep existing R1 `ask-reading` truth/uncertainty boundary: a source assertion is not world truth; unsupported questions or quotations abstain.
- `study-reading --compare` is optional; long reading sessions do not silently fail when their accumulated observations exceed the comparison cap.
- Explicit `compare-reading` CLI can compare all sources or a single source.

## Note-first selection refinement (2026-11-15)

The initial implementation interpreted every raw sentence pair directly. That diverged from the owner's two-stage reading requirement. A documented engineering correction now **selects candidate pairs using the first-pass compact temporary notes**. Only candidates with at least one shared distinctive note token reopen original source text for the second-pass programmed interpretation. This visibly separates recurrence as an **attention signal** from the evidence needed to support a relationship. Unshared-but-meaningfully-related paraphrases may be missed; the algorithm is still not a learned parser. The correction and its 34 passing tests are recorded in `agents/tasks/READING_PATTERN_RATIONALE_AMENDMENT.md`.

## Evidence, alternatives and rollback
- Existing surface-Jaccard candidate matching alone: cannot say why similar text is relevant and can conflate role swaps or factual negation.
- Full neural pattern induction: experiments E137/E138 demonstrated significant out-of-template failure or equivalence to cheap memory; not justified for automatic promotion.
- Current programmed second-pass comparison is transparent, limited, auditable, and a baseline for later learned representations.

Local focused suite: **32 passing tests** on reconstructed isolated R0/R1/R2 subset; full installed repo suite and independent reviewer remain pending due environment/network/CI credit constraints. No G00 or Academy qualification is granted.

Rollback the R2 branch (patterns.py, CLI flags, registry registration and test/docs only) without deleting R1/R0 SQLite records or touching accepted checkpoints.
