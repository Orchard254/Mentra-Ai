# M001-R0 — Active reading memory experiment (2026-11-15)

**Disposition: bounded engineering pilot succeeds on source integrity and recall separation, but does NOT establish semantic reading or neural learning.** This is the first implementation component of M001, not a new research-generation claim.

## Protocol and inputs
Precommitted in `research/m001-reading-validation/PROTOCOL.md` on GitHub before pilot code was run. Twelve fictional documents, 20 observations each (240 total), using 7 fixed mixed-positive, negated and quoted sentence forms, seeded 12–17 (development) and 200–205 (fresh draws from the same generator family). Since both draws reuse the same forms and vocabulary, the second set is **not** an out-of-distribution exam. Separately authored 12-sentence negative packet used for safety tests; this is not a blind language benchmark.

Reading flow: ingest exact source and spans into append-only SQLite rows; retain first four raw word tokens per observation as temporary sketch; recall uses only these notes; compare overlapping content tokens to propose provisional, non-truth links; review reads the source-derived observation tokens and retains one additional document-rare content token per sentence, max five. This is programmatic note selection, **zero trainable parameters**, not an intelligent 'temporary neuron'. No pretrained teacher, API, or new neural checkpoints.

## Actual pilot measurements
Content-word **storage coverage**, NOT correct answers, truth, recall from a learned model, or sentence paraphrase quality. Each observation gets identical four-word initial budget, and compared arms get five tokens.

| Condition | Mean distinctive content-word coverage, 240 observations |
|---|---:|
| Closed-book 4-word first-pass notes | 21.10% |
| Matched-budget random extra fifth word | 27.79% |
| Matched-budget passive first five words | 29.52% |
| Gap-directed source review (5 words) | **30.95%** |
| Unrestricted original passage available (oracle) | 100% |

Review gains **+1.44 points over the passive 5-token baseline** and +3.16 over a random extra word. The gap is small and largely reflects prioritizing high-IDF words after rereading; it cannot be used as evidence of learning to read. The tool did not generate independent paraphrases or solve factual questions. Full source retrieval remains vastly superior for accurate factual recall and should remain accessible to the evidence ledger when an answer is requested.

## Functional checks
- 8/8 local pytest checks passed, including a separate 12-sentence negative packet.
- Closed-book recall's SQL selects only `observations.id`, `ordinal` and `notes.recalled_tokens`, never `raw` / `documents.original`. Explicit `inspect` and `review` are allowed to access source.
- Exact source substrings/positions and SHA256 persist, reimport is idempotent, altered source with existing ID raises an error.
- Negated, quoted, swapped-role and poster/near sentences are preserved as separate unverified evidence, and all automatically discovered pattern links are **provisional**, never confirmed facts.
- Two pilot executions generated exactly the same `RESULTS.json` SHA256, including all 12 generated-world records.

## Important failure modes
- Heuristic sentence splitting can fail on abbreviations, multilingual punctuation and complex quotations.
- Four/five token sketches have **low coverage** and are not meaningful explanations; even selected gap tokens (e.g. `every` or `during`) may not be useful facts.
- Shared words are not shared meanings or causal relations. No autonomous co-reference, negation semantics, independent corroboration, contradiction resolution or evidence-grounded Q&A.
- Quotation/negation are simple cue flags, not verified speech-act interpretation.
- Source-data rights/privacy and safe local DB permissions remain operator responsibilities; no internet ingestion or scraping.
- The first M001 source code is in a feature PR and has **not** been checked with the full private repository's `mentra doctor`, architecture suite or integration suite because the repo is not clonable in the isolated runtime. It must remain a draft until those checks and independent review are performed. GitHub Actions hosted CI remains credit-constrained.

## Engineering decision
Keep a source-faithful ledger and closed-book note interface as a **read-side subsystem**, not as autonomous knowledge. Build evidence-aware questions and a separate learned relation proposer only when tests show need; don't discard the source in favor of lossy notes. M001 implementation starts with read/recall/review/inspect/provisional-pattern CLI. Do not modify accepted Academy weights.