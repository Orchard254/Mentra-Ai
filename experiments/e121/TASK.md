# E121 research contract — multi-hop relation composition

**Owner request:** Continue research after E120. Investigate whether a new trainable component transfers from short chains to longer mixed-type paths, with unseen graph node representations, while preserving all previously learned skills.

**Parent:** The exact frozen E120 research lineage (from draft PR #118, stacked on E119), **not** original unavailable E105 official Academy weights. No update to `main`.

**New trainable module:** one `SharedHop` row-scoring neural net per source seed, **15,042 parameters**. E119 source memory/type representations and E120 saved composer are loaded and fingerprinted read-only. The E120 composer provides a control, NOT the new model's initialization. E106–E118 ancestor checkpoint files remain unchanged in the full ZIP.

**Training protocol:** Four categorical **synthetic** edge relations (`action`, `part`, `uses`, `located_in`) are all present in training. Every new example contains a graph of 12 nodes (one frozen E119 parent-key root, 11 independent Gaussian random node keys) and 48 shuffled directed typed edges. **Exactly one outgoing edge per node per relation type**. Teacher calculates the final node ID by executing the path in the *data generator*; the model receives only final node supervision. Train lengths 2 or 3, 650 AdamW updates, 3 source seeds (1301, 1302, 1303), checkpoint selection on disjoint E119 development parent categories and length 2/3 prompts only.

**Evaluation:** E120-composer-heldout E119 alias identities and entire parent categories; lengths 4/5 and 6/8/10 unseen in the new E121 training, larger 24 and 48 node synthetic graphs; identical test graphs for trained-multihop and equally sized **onehop-only training** control. Additional control: the **existing frozen E120 scorer** explicitly iterated on 2-type graphs with zero E121 training. A perfect symbolic typed graph traversal is mandatory.

**Boundary:** Never infer that this proves real-world semantic knowledge, unseen relation predicates, discovered recursion, arbitrary graph reasoning, or catastrophic-forgetting solution. The **loop count, query/key feature comparisons and graph edges are engineered**. Previous E119 learnt the *real* alias and parent identities; only random synthetic extra-node key representations are fresh each episode. All semantic labels for these extra edges are arbitrary. A symbolic traversal requires no model training.

**Success criteria:** Parent fingerprints unchanged, 13 focused tests and full inherited regressions pass, archive sha-manifest verifies and a clean-extracted retrain reproduces exact weights. Report even a negative transfer result. Do not merge or promote research PR.