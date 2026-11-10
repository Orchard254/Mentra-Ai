# Mentra V40 pre-fresh verification and developmental evidence

**2026-11-10; development evidence only.** Research PR #26 remains draft/unmerged. None of the reserved fresh seeds `60201–60205` has been used in this record.

The V40 graph mechanism, neural-only negative pilot, prospective protocol and 16 focused tests were committed to GitHub before fresh. **Six of six Git blobs were remotely re-read and matched exactly** the tested local source/protocol:

| Path | Git blob SHA-1 |
|---|---|
| `mentra/model.py` (original native model) | `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` |
| `mentra/native_relational_chain.py` (prior V39 harness) | `c0a01d17c0fa1a23eeea762081b0f8932aad4616` |
| `mentra/factor_transfer.py` (failed neural-only developmental pilot + common data generator) | `b953eeca0c9bf70c76d8b9ef80d7763b781ccaa6` |
| `mentra/interventional_graph.py` (frozen prospective method) | `15793fc1bcfa0f75a81a2a8a7904d7301facc36f` |
| `tests/test_interventional_graph.py` | `ec0438de617a718a3ffc7dfb7e512fdab2fe95df` |
| `docs/research/NATIVE_INTERVENTION_FACTORS_V40_PREREG_2026-11-10.md` | `b1b757ccd649599e16df1a2dcfeb71311785b653` |

**Local tests:** `PYTHONPATH=. python -m unittest discover -s tests -p test_interventional_graph.py -v`: **16/16 PASS**. Tests include all six arms' short smoke run, state graph identification, semantic abstention, corrupt action-ID refusal, odd-cycle rejection, factor-bits-up-to-sign check, the absence of degree-three four-way parity basis, readout immutability, input partitions and no old-label replay invariants. Isolated Python 3.13.5 / PyTorch 2.10.0+cpu. This does not assert original repository-wide CI.

**Exploratory full developmental study** seeds `60101–60103`, 160 current-task optimizer steps ×32, 16 active labels per skill (64 for random raw MLP). Full raw JSON file SHA-256 **`354e325148af4ea9884963fc348f5342cd25834c49a8c66fb78dc1e676e7c9e4`**:

| Arm | New five skills correct /1,920 | 6-skill chains reaching >=95% heldout |
|---|---:|---:|
| graph_active16 | **1920** | **3/3** |
| graph_random16 | 1220 | 0/3 |
| graph_degree3_active16 | 1727 | 0/3 |
| raw_mlp_active16 | 1640 | 0/3 |
| raw_mlp_random64 | 1893 | 2/3 |
| oracle_active16 | **1920** | **3/3** |

The 16 active labels cover every possible binary factor configuration, so this is **complete finite-state support**, not an unseen factor-combination generalization. Factors are **symbolically inferred** by a graph-color rule from 512 **action-labelled** transition triples. The polynomial degree-four interaction basis is engineered; the task-specific coefficients are neural-learned. Source native model is separately pretrained and frozen but **not used as an input** to the factor graph/readouts. Across development, independent old modules retain correct answers by structural isolation. Rewiring the known negation marker without announcing semantic change leads to **0/128** correct in each affected task/seed, demonstrating a decisive open-world safety failure. This is recorded, not hidden.

**Fresh protocol locked:** seeds `60201–60205`; six arms; full acquisition target >=4/5 complete six-task chains; no changes to source/test/prereg after reading fresh. Additional source and reserved-seed costs must be included in adjudication; source pretraining is not credited as transfer to factor models.