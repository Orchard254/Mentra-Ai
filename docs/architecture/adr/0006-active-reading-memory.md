# ADR 0006 (proposed) — Active-reading observation memory, isolated from Academy weights

**Status:** Proposed, needs independent technical review. 2026-11-15.

## Context
E132–E139 showed that surface repeated patterns alone do not safely imply facts. The owner requested reading first: preview, process sentences into temporary representations, compare after ingesting the context, perform closed-book recall, identify missed information and review. The official Academy contract requires one unchanged accepted neural lineage and disallows treating an experimental memory as a passed skill.

## Decision
Activate the existing `memory` domain **only for the separately named observation ledger and temporary note component** in `continual.py`; do **NOT** claim Academy continual-weight learning is operational. Use Python standard-library SQLite for original text/offsets/provenance and separate compact note records. `recall` SQL selects notes only and never source; `review` is a separate explicit source-based correction operation. Pattern comparison creates provisional links, not category membership or validated knowledge. CLI commands are added to the existing maintained `interfaces/cli.py` without modifying native model/checkpoint paths.

This is bounded M001-R0 engineering infrastructure, not a learned neural mechanism. The word budget (4→5) is a test constraint; concept discovery, paraphrasing, factual question answering, independent evidence verification, causal reasoning, spaced review and neural weights remain future milestones. Source replayed with an identical content hash is idempotent; colliding source keys fail closed. The original text must not be treated as true just because an observation was recorded.

## Risks and alternatives
- **Risk**: A static overlap proposal is mistaken for semantic understanding. Mitigation: output always `provisional_not_truth`; no fact promotion interface.
- **Risk**: Nondeterministic parser fails on quoted abbreviations or multilingual scripts. Mitigation: preserve exact original and offsets, add negative tests, limit supported input claims.
- **Risk**: Reader module misinterpreted as finished continual-learning memory. Mitigation: registry/README mark read-side activation and ongoing Academy retention gap.
- **Risk**: Database stores sensitive text. Mitigation: local-only path, no network, operator responsible for file protection, no raw corpus committed.
- Alternative: independently pretrained LLM and vector DB rejected for M001, because it would conceal Mentra's own learning and introduce dependency/cost.

## Rollback
Revert the feature PR; accepted Academy model/checkpoints and prior experimental branches stay untouched. Back up SQLite databases before future migrations; no migration is introduced yet.