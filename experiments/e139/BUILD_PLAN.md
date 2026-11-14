# Mentra — Build phase v0.1 (after E139)

**Decision (2026-11-14):** End the broad E-series research stage. Proceed with an inspectable minimum learning system. No E119–E139 draft model is authorized for merging into the accepted Academy student. Never count a synthetic metric as proof of general understanding.

## The machine we will actually build

**Observation ledger** (persistent, append-only) receives raw text, observation timestamp, source/document/session identity, original span/offset, proposed entity mentions and event provenance. Nothing is assumed true merely because it was observed. Keep each observation retrievable and correctable; provenance should be first-class, not replaced by a simple event ID.

**Signal analyzer** emits separately typed candidates: repeated pattern, novel phrase, entity identity, direction/roles, negation, attribution/quotation, contradiction, temporal change and predictive surprise. Frequency is an attention priority only, not a truth or consolidation score. Every candidate must link back to the exact observed spans. No hardcoded 'goat is animal' label mappings.

**Provisional pattern store** accumulates candidate equivalences and their supporting and counter-evidence with explicit states: UNSEEN, PROVISIONAL, DISPUTED, VALIDATED. Store aliases and unknowns without overwriting existing relation representation. Two repeated observations are not automatic truth; independence and contradiction handling are required.

**Working-memory evidence retrieval** uses an interpreted query type, e.g. entity→category, category→members, relation between entities, missing fact. It retrieves multiple provenance-backed candidates, does not manufacture facts from overlap, and must be able to answer 'insufficient evidence'. Answer generation is a separate renderer, initially a transparent template, not a claim that Mentra independently learned to write.

**Learning interfaces** allow later neural components (encoder, selection, relational representation, latent plasticity) to be swapped in behind measurable APIs. Each must beat the simple memory, TF-IDF and nearest-neighbor baselines on independent, diverse, withheld tests to become part of the build.

## First implementable milestone: MENTRA-M001 — Evidence Memory CLI

Ship a local Python package and SQLite persistence, with:

- `mentra observe corpus.txt --source <id>`: persist each observation and source provenance; detect candidate mentions/patterns without assigning fact truth.
- `mentra inspect <observation-id>`: show raw span, extracted signals and all linked hypotheses.
- `mentra relate <hypothesis-id>`: show supporting/counter-evidence, provenance and state. No self-approval from simple two-count threshold.
- `mentra ask "list known animals" --explain`: return directly supported items separately from inferred candidates and unresolved/contradictory items, with evidence references.
- `mentra evaluate <frozen-benchmark>`: report correctness, false facts, retrieval/abstention, old-knowledge retention, error explanations, and rule-vs-learned baselines.

**The first merge candidate is the ledger and explainable retrieval layer, not an artificial 'understanding' score.**

## Pre-merge acceptance criteria (M001)

1. Raw source span and provenance survive storage/reload; repeat imports are idempotent.
2. Entity/category known-member retrieval works in *both* directions on a separate manually annotated 60+ sentence benchmark (no hidden category leakage). No false member from 'near an animal poster'.
3. Negated, participant-reversed, quoted and time-shifted examples are retained as distinct evidence; neither a string matcher nor co-occurrence frequency can assert a false fact.
4. Two copies from the same original source cannot masquerade as independent corroboration.
5. `ask` can abstain, explain its evidence and distinguish **observed**, **inferred**, and **disputed** relationships.
6. Regression suite from E132–E139 is versioned, with independent authored examples and cheap lexical/graph baselines.
7. All tests pass locally (GitHub Actions currently constrained by user account credits); no unreviewed migration of E-series research code into main.

## Next two bounded build stages (not endless experimentation)

**M002 — Learned pattern proposals:** Train a compact neural encoder to propose candidate interchangeable phrases and role relations from observations, while the M001 evidence ledger remains source of truth. Evaluate out-of-family wording and independently authored examples, and compare with lexical + graph baselines. Do not program relation answers into gradient labels.

**M003 — Provisional learning/consolidation:** Attach a separately versioned trainable adapter or neural assembly candidate, test plasticity/retention, and promote only on specified generalization/false-claim gates. No irreversible overwrite of the accepted model without audit and rollback.

## Release policy

- E139 positive staged-memory gate passed but **the final safety gate failed**: false acceptance 36/36 for negation, participant reversal and quotation; false consolidation 36/36 from two correlated misleading sources. The current E139 algorithm is an **experimental example and negative regression harness**, not a safe production component.
- E138 near-perfect normalized sentence equivalence was tied by a non-neural co-observation graph; do not ship it as proven language understanding.
- Keep `main` unaffected until M001 is independently reviewed and locally tested. Draft PRs remain drafts.