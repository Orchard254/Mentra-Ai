# ADR 0007 — Source-constrained evidence retrieval for M001

Status: research/implementation draft, not merged or Academy qualified (2026-11-15).

## Decision
Connect the existing M001 observation ledger to a **separate conservative evidence interpreter** (`src/mentra/memory/evidence.py`) and the existing `mentra` CLI through `ask-reading` and `study-reading` commands. The learner does not receive semantic labels or new neural gradients. It extracts a small, explicitly documented subset of direct sentence constructions using **programmed regular expressions**. Every reported match includes its exact source ID, observation ID, character span, SHA-256 and quotation. Every answer is framed as what a *source claims*, not what is true.

## Rationale and boundaries
Previous E135/E139 prototypes produced false assertions from negated, quoted, role-reversed, or correlated evidence. This implementation errs on the side of abstaining on unfamiliar syntax. It avoids claiming that frequency, note overlap or duplicate sources establish a true fact. It handles two sources making contrary statements by returning `conflicting_source_statements`. A source-level assertion alone is `source_asserts` or `source_denies`, with no truth promotion. The existing temporary pattern comparison remains `provisional_not_truth`.

The `study-reading` command explicitly sequences **read → closed-book recall → surface-pattern inspection → optional source review → evidence retrieval**. `ask-reading` may query multiple retained documents. The source-reading step is intentionally **open book**, distinct from closed-book recall; no accepted Mentra Academy weights or checkpoint files are ever loaded or changed. The native F1 student remains independent until independently proven reading, language and retention competencies are available.

## Supported subset / limitations
Initial supported direct assertions: `X is a [type of] Y`, `X is not a Y`, `X eats/drinks/follows/protects Y`, `X does not eat Y`, `X never eats Y`, `Y is eaten/protected/followed by X`, `X is [not] near Y`, and `it is not true that ...` for recognized simple clauses. Queries: `Is X a Y?`, `Does X eat Y?`, `Is X near Y?`, `What does X eat?` and related verbs. Quotations, hearsay, complex clauses, embedded implications, conditionals, ambiguous polarity and unfamiliar constructions **abstain**. Evidence is limited to the observed direct syntactic statement; no external fact checking, semantic inference or multi-hop reasoning.

The regex lexer and word-boundary rules are a scaffold, not a learned neural representation. Other variants and languages require their own explicitly tested machinery. Results are not evidence of general language understanding.

## Risk and rollback
User-selected local SQLite paths may contain private material. Use an access-controlled path; no automatic upload, web retrieval or publication of passages. If contract tests fail, revert this stacked R1 branch; M001 R0 and accepted Academy remain unchanged. Full repository and independent review gates are still mandatory before merge.