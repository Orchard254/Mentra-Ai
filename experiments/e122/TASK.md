# E122 Research contract — unknown stopping point, missing links, competing answers

**Status:** exploratory continuation from draft E121, not official Mentra Academy qualification or accepted architecture.

**Question:** Can a new trained neural component decide CONTINUE / ANSWER / MISSING / AMBIGUOUS on structured typed graphs without receiving the path depth, while preserving E119–E121 weights?

## Frozen lineage

- Load actual saved E119 relationship-memory and type-link weights, E120 learned two-hop weights, and E121 learned four-relation row scorer, seeds 1301/1302/1303.
- Freeze all loaded weights; no update to E106–E121 artifacts. Historical original E105 single-student weights are still unavailable.
- Train only E122 `StopPolicy`, 2,980 parameters, newly initialized per lineage.

## Protocol

- Train 900 graph episodes / seed, depth 1–3, 12 nodes, balanced stop-at-terminal, missing next edge, and two-conflicting-edge outcomes; synthetic type and destination tables are randomized. Each training trace has 1–3 CONTINUE decisions, then the final outcome. These traces are **teacher-generated graph traversal traces**, including intermediate correct nodes; unlike E121's final-answer-only supervision, E122 DOES receive intermediate action labels in training.
- New gate input: terminal marker plus 10 numeric neural-row-score / dot-product / relation-type features. No gold path length, gold node ID or true edge count; graph has node-local next-relation instructions (provided by the synthetic generator).
- The outer step-by-step traversal and selecting the top E121 row are **preprogrammed**. The terminal marker is an **explicit supplied feature**. This is NOT learning a graph algorithm from raw text.
- Choose policy checkpoint using development traces only; hold out E120/E121 alias and parent groups for task tests. Earlier E119 already recognizes these groups: **not novel natural-language identities**.
- Main exams: 12 nodes 1–3 hops; 12 nodes 4–6 hops; 24 nodes 7–9 hops; 48 nodes 4/6/8 hops. Same underlying generator but fresh seeds. Three independent model initializations each examine synthetic episodes.
- Post-hoc fresh RNG stress: 24 nodes 6 hops and 96 nodes 10 hops. Compare to randomly initialized policy, feature-removal ablations, fixed geometry thresholds, exact graph search.

## Primary gates and truthful decision

Pass conditions: all earlier fingerprints unchanged; positive train-time optimizer effect on E122 only; end-to-end accuracy significantly above random policy; no gold depth exposed at runtime; report missing/ambiguous class accuracy separately; compare with exact graph and fixed threshold baselines; preserve failure cases; clean archive verification plus focused regression tests. Do **not** merge or promote based on this locally constructed exam.

Caveats: synthetic unique node ID vectors, supplied request type at each node, an explicit terminal marker, and a hand-coded hop loop; deterministic lookup and thresholds are 100% accurate by construction, so neural success does not establish autonomous logic discovery or a superior algorithm. Not externally blinded; controls conceived after the initial main scores.