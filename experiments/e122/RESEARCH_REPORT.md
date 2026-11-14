# Mentra E122 — Learned stop / missing-edge / ambiguity decisions

## Scientific question
Can a new trained component choose to keep following relationships, stop with an answer, or abstain because the next link is missing or conflicting, on graph paths with **no supplied hop count**? Does practicing 1–3 hops transfer to longer chains, using actual previously trained E119–E121 components without changing their weights?

## Implementation and provenance
- E119 frozen relationship memory & type-link learner generate the previously learned root representations; E120 prior two-hop neural head restored as read-only lineage; E121 **saved four-type learned matcher** used to rank edges at each hop.
- Three parent model seeds 1301/1302/1303, with actual checkpoint fingerprint checks. This is the **E106 surrogate research line**, not original missing E105 accepted student and not a canonical Mentra Academy model. Earlier sources are included unchanged in the archive.
- Only the new E122 **2,980-parameter** `StopPolicy` receives optimizer updates. Input has 11 structured features: terminal marker, top two frozen E121 row scores/margin, row-key cosine scores, requested relation agreement, two attention probabilities and entropy. Training examples are oracle-labeled **intermediate steps** (1–3 CONTINUE signals plus final status), unlike E121's final-label-only objective.
- **Engineered in advance:** an explicit boolean terminal marker, a per-node requested relation type, an outer bounded loop (maximum 12), top-row selection by frozen E121, and graph-based teacher labels. E122 does **not** discover unbounded iteration, learn all predicate semantics or choose how to construct its own reasoning task.
- 900 synthetic graph episodes per seed, 2,700 per-seed step labels; source training depths **1,2,3**, 12 nodes and balanced terminal/missing/ambiguous outcomes; 400 maximum AdamW steps, selected checkpoint on development **macro recall only** (best at steps 50/25/25). 3 saved new gate fingerprints.

## Main held-out results

| Examination (three seeds pooled) | Neural E122 | Fixed-threshold heuristic | Exact symbolic |
|---|---:|---:|---:|
| Held-out alias identities / 1–3 hops | **1,073/1,080** | 1,080/1,080 | 1,080/1,080 |
| Held-out parent groups / 4–6 hops | **1,073/1,080** | 1,080/1,080 | 1,080/1,080 |
| Held-out parent groups / 7–9 hops / 24 nodes | **807/810** | 810/810 | 810/810 |
| Held-out parent groups / 4,6,8 hops / 48 nodes | **808/810** | 810/810 | 810/810 |
| **Total** | **3,761/3,780 (99.50%)** | **3,780/3,780** | **3,780/3,780** |

Outcome by teacher label across all main tests: terminal ANSWER **1,246/1,260**, MISSING **1,255/1,260**, AMBIGUOUS **1,260/1,260**. Individual runs: seed1301 1,258/1,260; seed1302 1,243/1,260; seed1303 1,260/1,260. Cases are **fresh synthetic graphs with random unit-vector node identifiers**; root aliases/parents were already taught to E119. Each seed sees its own generated graphs but they share one author-designed distribution. This is **not new lexical-semantic knowledge**.

The 19 main errors are reported with traces in `results/summary.json` and the per-seed reports; many are **unnecessary abstentions** (e.g. answering graph was incorrectly classified ambiguous). Do not hide these failures behind 99% aggregate accuracy.

## Post-hoc fresh-RNG / larger-graph controls

A further **648** graph episodes across 3 seeds, two suites (24 nodes x 6 hops; 96 nodes x 10 hops), 108 cases per seed/suite, each mode balanced:

| Gate or baseline | Correct / 648 |
|---|---:|
| E122 trained | **647** |
| Same network untrained, random initialization | 72 |
| Trained gate with terminal marker suppressed | 432 |
| Trained gate with frozen E121 confidence features suppressed | 632 |
| Trained gate with requested-type agreement features suppressed | 216 |
| Hand-written matching threshold (uses same graph features) | **648** |
| Exact symbolic graph traversal | **648** |

Only error in this second battery: **one false AMBIGUOUS instead of ANSWER**, on seed1302. Feature removal tells us terminal and relation flags matter, while old scorer confidence features add only a little beyond direct geometric matching. These are **post-hoc tests, not independently sealed**.

## What these results establish and do not establish

**Supported:** a small neural gate trained on oracle intermediate decisions learns to act on frozen E121 row evidence; it can reliably continue for more steps than seen in training, stop on supplied terminal tags and detect missing/competing rows on freshly randomized structured graphs, without changing predecessor weights.

**Not supported:** that Mentra independently discovered how to stop reasoning without an explicit terminal marker; that it can plan an unknown graph query from language; that it understands new verbs, nouns or real-world relations; that this architecture beats fixed thresholds/exact search (both got **100%**); that catastrophic forgetting has been solved. Missing-edge and ambiguous-edge cases are artificially engineered to be exactly resolvable from structured graph data.

The next scientifically meaningful experiment should **remove or corrupt explicit terminal tags**, present multiple possible destinations with probabilistic contradictory evidence, and require abstention under irreducible uncertainty. Include an external generator and truly new predicates rather than another variation of the same graph tables.

## Reproducibility and safety

Scripts: `e122_unknown_stop.py` for exact training/evaluation and ancestor fingerprint assertions; `e122_controls.py` for the later ablations; `e122_predict.py` for synthetic single-episode inference; `test_e122_unknown_stop.py` for local unit/regression tests. All outputs and failure traces under `results/`. Complete ZIP includes exact previous E106–E121 research artifacts and E122 saved gates; no binary checkpoints published on GitHub.

**No hosted GitHub Actions/full-repo CI claim**: owner's credit exhaustion prevents relying on it. Keep a new **draft-only stacked PR**, no changes to production `main`, no Academy checkpoint promotion. Run clean extraction tests and fingerprint verification before using this as evidence.