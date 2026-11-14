# E121 research report — apparent long-path generalization, but architectural dependence

## Question
Can a newly trained neural matching head, initialized independently from E120's scorer and trained only on short typed graph paths, compose 4–10 relations, use shuffled graph facts rather than cached answers, and preserve the old model lineage?

## Protocol and lineage

The latest available model is the E120 experimental surrogate, NOT the unavailable original E105 or Academy student. The E119 relationship/type learner provides **frozen** root query and parent-key representations; the E120 composer is loaded read-only to verify provenance and as a separate two-type control, not transferred as weights. The E121 fresh scorer has **15,042** parameters per seed. E120's prior lineage was documented as **269,407 old + 18,385 E120 = 287,792** parameters; together with E121, **302,834**. All three frozen source model seeds 1301/1302/1303 were evaluated. E119/E120 checkpoint SHA-256 and model fingerprints match before/after; other ancestors in the archive were never opened for optimization.

Training synthetic graphs have **12 nodes, 48 shuffled edges**, four categorical relation types, exactly one outgoing edge per node per relation type. Root node key is from the learned E119 parent embedding; 11 additional node keys are newly sampled 48D Gaussian/unit-normalized vectors. On every episode graph values/links are resampled. Source aliases are E119-learned identities. The model sees the requested ordered relation sequence and graph table, not the gold path; only the final node identity supervises learning. Training depths 2/3, 650 CPU AdamW steps, checkpoint selected on E121-disjoint dev parent categories for depths 2/3. Three independently initialized source seeds. A recurrent **for-step loop**, the number of required steps, query/key features, typed-edge representation and answer-scatter operation are supplied by the architecture.

## Main matched evaluation

Same fresh graph cases for multi-hop trained model vs equally sized and identically optimized one-hop-only control (650 steps, selected only by one-hop dev), and a guaranteed-correct symbolic traversal.

| Node count | Chain length | Multi-hop trained | One-hop trained | Symbolic |
|---:|---:|---:|---:|---:|
| 12 | 4 | **864/864** | 796/864 | 864/864 |
| 12 | 5 | **864/864** | 764/864 | 864/864 |
| 12 | 10 | **864/864** | 696/864 | 864/864 |
| 24 | 10 | **864/864** | 676/864 | 864/864 |
| 48 | 4 | **864/864** | 775/864 | 864/864 |
| 48 | 5 | **864/864** | 749/864 | 864/864 |
| 48 | 8 | **864/864** | 689/864 | 864/864 |
| 48 | 10 | **864/864** | 661/864 | 864/864 |

The exact other graph sizes and depths are in `results/matched.json`. One-hop baseline is perfect on long paths for **2 of 3 seeds**, but fails increasingly at longer depths for seed 1301; hence a gain in reliability, not necessarily a newly discovered algorithm.

## Strongest older-model control

The *existing frozen E120* row scorer, simply repeated at each hop by an explicit loop, is already **863/864 (99.9%)** on 48-node 8-hop paths with its original **two** relation types, and similarly near-perfect at other depths. No E121 weights are required. This makes a broad claim of new multi-hop reasoning **unjustified**. E121 expands to **four** supervised categorical edge types and makes the repeated routing stable across these three seeds.

## Counterfactual, negative and chance controls

On 1,152 same-schema test cases (3 seeds × 384), all post-hoc:

| Intervention | Correct / 1,152 |
|---|---:|
| Untrained E121 same architecture | 199 |
| Wrong requested relation (target unchanged) | 90 |
| Query roots shuffled across batch | 717 (many share a parent) |
| Source edge keys misaligned | 148 |
| Edge destinations misaligned (target unchanged) | 116 |

The model depends on the supplied relation sequence, sources and candidate values, and responds to changed graph facts. The E121 `case_audit.json` contains 180 per-case predictions with actual shuffled table rows and gold traversal paths, purely for verification. The graph target is never passed through E121's forward computation.

## Critical limitations

1. **The graph traversal loop is explicitly programmed**. E121 trains the *per-hop selection weights*, not how to discover, plan or terminate variable-length reasoning independently.
2. **The learner is trained on synthetic single-valued tables.** There is always exactly one outgoing edge for each node/relation. Missing links, multiple valid answers, cyclic semantics and real-world uncertain knowledge are not evaluated.
3. **All four predicate labels are known during training**. The test varies their *sequences*, not unseen predicates.
4. **The newly sampled node keys have no semantic identity** and are fresh random vectors, not meaningful previously unseen words. The alias/parent roots were already learned in E119.
5. A deterministic symbolic join gives **100%** everywhere, and E120 already matches nearly as well on 2-relation versions.
6. All heldout tests use the same local graph generator, not externally generated or sealed cases. The post-hoc controls were chosen after initial results.
7. **Original E105 source checkpoint absent**; this is research lineage E106–E121, not an Academy-accepted single-student trajectory. No proof of resolved catastrophic forgetting.

## Evidence and decision

Three E121 checkpoints and three single-hop checkpoints, root/source checkpoint provenance, E120 no-training control, matched test graphs, stress controls, 180 case audits, and local 13-test suite are recorded in the full ZIP and source branch. All inherited weights remain unchanged. CPU-only / no paid compute. GitHub Actions and the official full-repo CI are not verified.

**Verdict:** A trainable per-hop neural matcher reliably generalizes to longer synthetic relationship chains and larger tables within this engineered schema, with some benefit from short multi-hop training compared with one-hop-only training. **Do not promote as learned autonomous relational reasoning**; prioritize evaluations with truly missing edges, new predicate semantics, uncertain answers and independently sourced new relationships.