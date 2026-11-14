# E123 — strict scientific results and negative controls

## Research question

Can a new neural component trained under strict freezing decide when enough evidence exists to answer, stop for missing information, or abstain under contradictions, **without the explicit terminal marker used in E122**?

## Saved ancestors and train updates

Three E106-surrogate descendant lineages, seeds 1301–1303, were restored from actual saved local E119/E120/E121/E122 model files. E123 inference reads frozen E119 learned root representations, frozen E121 trained row scorer and a **new 3,364-parameter MLP**. The E122 gate is unchanged and evaluated as an old baseline only. The full earlier research skills are retained in the downloadable ZIP, but the E105 true Academy model remains missing.

Three 400-step AdamW training runs, each 840 synthetic train episodes, each 210 separate dev episodes. Only E123 weights are optimized. The best dev macro recall was 1.0 in all seeds; checkpoint steps in per-seed files. Earlier checkpoint bytes, model fingerprints and old outputs were not updated. Frozen model SHA hashes in `results/aggregate.json`.

## Synthetic task (limitations explicit)

Each generated graph stores 12–96 nodes, shuffled edges, four pre-known requested relation types, and **two answer witnesses per node** with independent-source IDs and confidence. The graph contains **no terminal flag at any node**. The teacher defines acceptable supported testimony using confidence >=.70 from two distinct sources; same supported values yield ANSWER, different values yield CONFLICT. If neither sufficiently supported answer exists, follow one uniquely matching link, or return CONFLICT for multiple destinations, or INSUFFICIENT for none. This external teacher generates gold decisions for supervised training, not runtime inference.

**Engineered assistance remains:** frozen matching-friendly E121 row scores and relation-type comparisons, two witness agreement and independence features, explicit action classes, local graph structure, externally supplied relation at each step, and fixed Python outer loop (max 12 hops). This is not evidence of free-form reasoning, latent semantic transfer or a new learner discovering stopping conditions.

Strict exam correctness requires a correct outcome **at the correct node**, not merely the same action name. A preliminary action-only audit mistakenly counted one wrong stop node in the first large-graph examination; this was corrected before the full final report. All final scores use node-aware metrics.

## Primary heldout outcomes (all 3 ancestor seeds)

| Setting | Correct E123 / total | Feature-threshold baseline | Exact teacher oracle |
|---|---:|---:|---:|
| New aliases, 1–3 hops, 12 nodes | 1,504/1,512 (99.47%) | 1,512/1,512 | 1,512/1,512 |
| New parent categories, 4–6 hops, 24 nodes | 1,500/1,512 (99.21%) | 1,512/1,512 | 1,512/1,512 |
| Heldout parents, 7/9/10 hops, 48 nodes | 1,130/1,134 (99.65%) | 1,134/1,134 | 1,134/1,134 |
| Confidence around .70, 4/6/8 hops, 48 nodes | 979/1,134 (86.33%) | **1,131/1,134** | 1,134/1,134 |

The near-threshold by-mode E123 performance is especially revealing: `answer` 113/162, `witness_conflict` 112/162, `early_answer` 110/162, while `missing` and `edge_conflict` are 162/162 each. Mentra still struggles to calibrate high/low testimony at the threshold and is not safe to use for real high-stakes evidence.

Note: all three runs use the same curated synthetic generators and E119 already-known parent identities. They're distinct generated graph episodes and independent head initializations, **not three independently authored datasets**. Test conditions and the threshold were designed by the experiment author, not independent examiners. The family grouping is E121/E122's root split, not new-world-vocabulary generalization.

## Extra ablations (post-hoc; equal 504 graph cases)

| Model / perturbation | Correct |
|---|---:|
| E123 trained, full evidence | **502/504** |
| E123 with witness features zeroed | 294/504 |
| E123 with link features zeroed | 0/504 |
| E123 randomly initialized | 0/504 |
| Earlier frozen E122 gate, no terminal flag | 294/504 |
| Handwritten feature-level logic | **504/504** |
| Exact graph oracle | **504/504** |

Fresh 96-node / 7–10-hop stress: E123 **621/630**, feature rule **630/630**. Handcrafted logic still wins, as expected from a synthetic task with explicitly defined witness and graph semantics.

## Post-hoc evidence interventions

| Change made after graph generation | E123 correct |
|---|---:|
| Replace answer value with a new ID | 237/240 |
| Change agreed witness into two conflicting independent claims | 239/240 |
| Duplicate one witness's source identity (no longer independent) | **92/186** |
| Lower one witness's confidence below required level | **116/186** |
| Delete route edge at query source | 240/240 |
| Add a competing route at the source | 228/240 |

186 rather than 240: after changing once-answerable nodes, some synthetic graphs have no well-defined final decision before the 12-hop ceiling. Those cases are explicitly excluded from accuracy counts. The source-duplication and weak-witness errors undermine confidence in the learned rule despite excellent headline performance.

## Interpretation / next research test

- **Demonstrated:** a supervised component learns to combine the two kinds of observations (evidence sources and frozen graph matching) to stop or abstain on structured graphs, and transfers across longer synthetic paths with all old weights frozen.
- **Not demonstrated:** outperforming exact code, discovering logic or source independence on its own, resolving real-world contradictory testimony, calibrating uncertainty near a threshold, learning novel real facts, or solving catastrophic forgetting.
- **Best next falsification:** test with unknown source reliabilities, correlated witnesses hidden behind different IDs, conflicting probabilistic information, absent relation labels and independently authored graph protocols. Compare to Bayes/graph baselines and require safe abstention.

## Reproducibility and review status

Archive contains the full E106–E122 saved research lineage, E123 3 trained policies, original case-level errors and interventions, checksums, this report and frozen ancestor SHA list. CPU PyTorch 2.10, Python 3.13, pytest. Main/Academy not touched. Hosted GitHub Actions/full-repo CI not run or verified. Research PR remains draft; no merge or promotion.