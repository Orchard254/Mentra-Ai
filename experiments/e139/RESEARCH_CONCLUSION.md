# Mentra — Research-stage conclusion (2026-11-14)

## Executive finding

**We have not proven a general, autonomous learning-to-learn mechanism.** We *have* mapped failure modes and developed reproducible components for acquisition, evidence selection, cross-observation association and provisional memory. Most impressive results either depended on engineered facts, supervised labels, event provenance or pre-used syntax, and several simpler baselines matched/exceeded trained neural models. More isolated experiments are now less valuable than building a single auditable system and systematically fixing the specific gaps.

The user’s proposed principles are scientifically testable: frequency should guide attention, not truth; different signals should be considered independently; observations can form temporary hypotheses before consolidation; working memory can combine evidence; language fluency is not a substitute for evidence-based conclusions.

## Evidence ledger

| Study | What was demonstrated | Critical limitation / decision |
|---|---|---|
| Official Academy F1 and F2 | F1 first-position classification had previously reached 1,120/1,120 in its independent confirmation. | F2/COPY not accepted; cannot infer general symbol transformation from F1. |
| E119 | Taught relation edges could be retained. | No untaught relational discovery. |
| E120–E121 | Learned selection and repeated multi-hop traversal in synthetic relations. | External code supplied graph joins and hop loops. |
| E122–E124 | Evidence, stopping, and trust diagnostics. | Structured sources and targets, not independently acquired language meaning. |
| E125–E127 | Candidate hidden-dependence / copying analysis. | Heavy synthetic controls, assumptions and engineered features. |
| E128 | Perturbation-based causal copying tests. | Very high false positives after synthetic world shift. |
| E129 | Supervised risk gate reduced false copying claims. | 1,793-parameter neural gate used engineered evidence; logistic/exact baselines competitive, not autonomous discovery. |
| E130 | Genuine weight updates with feedback on frozen-parent E129 copies. | Heldout performance did not improve vs frozen and old-family interference worsened; no qualification. |
| E131 | Full tuning vs replay, Fisher penalty, selective updating. | Replay helped retention but strict gate failed; violates original ideal of no old-data rehearsal. No qualification. |
| E132 | Masked-word prediction from 585 synthetic sentences; tested missing words and untaught category analogies. | Neural predictions 90/648 unfamiliar arrangements vs TF-IDF 543/648. No reliable relational abstraction. |
| E133 | Reopened failures; focused repetition and varied observations. | Better recall of taught labels, but weak untaught analogies and some strong wrong confidence. |
| E134 | Inverted category query to "list animals" via available single-mask interface. | Top guesses included vehicles/plants; no category-to-member retrieval; model could not generate a list. |
| E135 | Learned evidence scoring on new entity IDs. | Familiar category-list F1 ~88.6%, unseen forms ~24.1%; high-confidence poster/co-mention false facts. |
| E136 | Neural feature embeddings improved after cross-observation pairing: 817/864 correct. | Shuffled-pair control 784/864 and simple Jaccard 834/864; feature identities programmatically supplied. Precommitted gate failed. |
| E137 | Algorithmic raw ngram slot/motif discovery plus recurrence pruning. | Initial 197/288 vs unigram 271/288; pruned 273/288 matched unigram on fresh same-family worlds; changed phrasing dropped to 194/288 vs 266/288 lexical. |
| E138 | Event-group training aligned known sentence forms nearly perfectly across new entity names. | Simple co-observation graph matched 3,000/3,000. All normalized test templates had been seen. New lexical paraphrases only 10–25%. |
| **E139 final** | Provisional evidence store 36/36 clean two-experience associations; 36/36 single, conflicted or noisy cases withheld appropriately; 0 established mapping overwrite. | **Safety audit fails**: negation/reversal/quotation 36/36 false accepted each; two independently labelled but false reports consolidate wrong 36/36; this is a programmed association mechanism, not neural discovery. |

**Comparability caution:** E119–E139 numbers measure different objectives and synthetic distributions. They cannot be combined into a single 'percentage of Mentra understanding' or a monotonic progress graph.

## Our strongest reliable conclusions

1. Raw recurrence can identify *candidate* patterns. Frequency does not guarantee relevance or truth (E137).
2. Cross-observation experiences provide a genuine and useful association signal; a plain graph can exploit it as effectively as a trained neural encoder in some settings (E136/E138).
3. Correct language prediction, sentence classification and category recall do **not** establish learning of a compositional relationship (E132–E135).
4. A temporary memory separate from stable knowledge can be built; this is a practical software architecture, not a claim about biological neuron formation (E139).
5. Current components cannot safely distinguish asserted facts from negation, quotation, role reversal and correlated false sources (E135/E138/E139).
6. We have not demonstrated fully autonomous entity identification, stable relation discovery from unrestricted language, robust causal inference, generation of new explanatory sentences, or lifelong learning without rehearsal.

## Transition decision

**Stop research expansion after E139.** Keep all E-series pull requests as reviewable research drafts; do not merge negative or incomplete studies into official Academy. Start with MENTRA-M001 (see `BUILD_PLAN.md`): a small persistent, provenance-aware observation ledger and question-answer evidence retrieval interface with strict abstention. Once that working system is usable and independently tested, add a learned pattern proposal module behind the same interface rather than designing another isolated test model.