# Mentra E121 — frozen-parent, trained multi-hop relation matching

**Research-only; not an officially accepted Mentra Academy student, and not proof that catastrophic forgetting has been solved.** Authentic E105 student weights are unavailable. This work uses E119's saved learned entity/type embeddings and E120's frozen checkpoint lineage.

## What is trained

A **15,042-parameter** `SharedHop` scorer consumes a query-key vector, a requested relation type, and a shuffled edge table. Its shared weights are applied repeatedly by an **explicitly programmed loop**. At each hop, a soft attention distribution over edge values becomes the next query. The only training target is the **final destination node ID**, not intermediate row IDs. All previously learned weights stay unchanged.

The four relation labels are `action`, `part`, `uses`, `located_in`, but the test graph edges are **synthetic random connections**: don't interpret the answers as genuine world facts. The source word such as `salmon` is an E119-learned alias for `fish`, used only to provide the root embedding. All other nodes in each test graph are newly sampled random 48-dimensional keys, not previously learned lexical meanings.

**Training:** 2- and 3-hop chains only, graphs with 12 nodes and 48 typed edges; 650 AdamW updates for each of three seeds. **Exam:** 4-, 5-, 6-, 8- and 10-hop chains and larger 24/48-node graphs, with completely different random graph instantiations and E121-heldout alias/parent root identities.

## Results (three seeds; repeated synthetic episodes)

| Same test graphs | E121 trained on 2/3 hops | Matched one-hop-only trained model | Exact symbolic traversal |
|---|---:|---:|---:|
| 12 nodes, depth 4 | **864/864** | 796/864 | 864/864 |
| 12 nodes, depth 10 | **864/864** | 696/864 | 864/864 |
| 24 nodes, depth 10 | **864/864** | 676/864 | 864/864 |
| 48 nodes, depth 10 | **864/864** | 661/864 | 864/864 |

All graph edges shuffle each episode. These are **synthetic repeated random graph cases**, NOT independent real-world relationship facts. An E120 frozen scorer **repeated under an explicitly given loop**, without E121 training, already achieved **863/864** on 48-node 8-hop tasks **with the old TWO relations only**. Thus much of the multi-hop ability comes from supplied architecture and previously learned matching; the E121 four-relation and multi-hop training mainly improved reliability within this artificial setup.

Post-hoc 1,152-case graph controls: **untrained E121 199** correct; wrong requested relations **90**; mismatched row source keys **148**; shuffled destinations with old labels **116**. E121 trained scorer performs correctly because it uses relation requests, source keys and dynamic edge values; it is not merely memorizing fixed alias-to-answer pairs.

## Run locally after extracting the complete ZIP

The archive contains sibling directories `mentra_e119`, `mentra_e120` and `mentra_e121`. From `mentra_e121`:

```bash
python e121_predict.py salmon part uses action located_in --seed 1301 --nodes 48 --graph-seed 42
python -m pytest -q test_e121_multihop.py
python e121_multihop.py               # retrain E121; overwrites its three local checkpoints
python e121_controls.py
python e121_legacy_reuse.py           # old E120 scorer iterated without training, 2 relations
python e121_singlehop_control.py      # 1-hop-only matched training control
python e121_matched_comparison.py
```

Expected **synthetic** answer for the first example: `node_33`. This **does not assert** salmon has any real-world `part→uses→action→located_in` property. The random graph is for testing path composition, nothing more.

## Reproducibility, leakage and open questions

- E119 memory/type and E120 scorer are restored from actual saved checkpoint binaries and verified; no inherited optimizer parameters are modified. Earlier lineage files from E106–E120 are packaged unchanged.
- New E121 weights: 15,042 trainable parameters per seed. Selected prior E120 lineage has ~287,792 learned parameters according to its own experiment accounting, for ~302,834 in total. E121 does not copy E120 composer's weights into its new scorer.
- **All four relation labels are present during E121 training.** There is NO test of an entirely unknown relation predicate.
- E121 test aliases and parent categories are held out **only from E121**, not previously unseen by E119.
- Training/validation/test graphs share the same generator and structural assumptions; they are not independently sealed.
- Exact graph traversal remains **100%** and requires no neural training; the architectural loop is provided. Real-world graphs are often incomplete, non-unique, noisy or variable-arity and are not tested here.
- See `RESEARCH_REPORT.md`, `TASK.md`, `results/analysis_summary.json`, `results/matched.json`, and archived checkpoint prediction audit.