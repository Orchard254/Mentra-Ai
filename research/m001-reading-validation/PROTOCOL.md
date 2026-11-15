# M001-R0 — Active-reading memory validation (pre-execution)

Status: bounded, engineering-only diagnostic, NOT an Academy lesson, not neural learning, and not a new E-series study.
Date: 2026-11-15.

Question: Can a program ingest unseen passages, construct bounded temporary observation sketches, perform closed-book reconstruction without reading source text, compare provisional word patterns, and subsequently use a separate source-based review to repair omissions, while preserving exact source spans and refusing to turn co-occurrence into factual truth?

Implementation: SQLite document/observation archive separate from compact working-note storage. An observation retains its source for auditing, but `recall` is contractually restricted to working notes; `review` alone can read raw source. Words are parsed using simple deterministic tokenization. Pattern comparison is overlap of normalized surface tokens, explicitly *not* semantics. Gap review retains one more distinctive missed content word per observation, up to a fixed five-token limit, without generating facts. The candidate observation memory is not a neuron and does not update existing Mentra weights.

Frozen metrics & controls:
- 12 generated fictional documents with 20 sentences each, split into 6 development and 6 fresh family-identical test documents, seeded and recorded. A separate manually authored 12-sentence style/negation sample probes failure modes. The generator is for engineering repetition, not a sealed scientific exam.
- Compare initial 4-token sketches, after one gap-directed review (5 tokens), and a matched-budget passive 5-token beginning-of-sentence baseline. Measure recoverable *content token* micro-recall, not semantic comprehension. Also report raw-source oracle coverage (100%) and word budget/observation.
- Must verify recall path never selects raw `text`/`raw` columns; storage/reload and duplicate import idempotency; uncertainty about interpretation; no unsupported `goat TYPE_OF animal` from `goat near animal poster`; negation, quotation, and reversed wording preserved as distinct raw evidence. No instruction-tuned model, LLM, or paid network calls.
- A second independently authored packet will be used for negative tests, not tuned into parser rules. Do not change thresholds or generator after viewing primary results. Improvement over passive is descriptive, not evidence of learning how to read. A failing or tied result remains in report.

Build boundary: if locally functional, draft a small M001 reader feature branch with module-registry activation, CLI commands `read`, `recall`, `review-reading`, `reading-patterns`, `inspect-reading`, corresponding focused tests, task contract and ADR. Keep official Academy student and accepted checkpoint unchanged. Hold PR for review; GitHub Actions unavailable due credit limits.