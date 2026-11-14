# Mentra E123 — Evidence-based stopping without a terminal flag

**Research-only experiment. Not a promoted skill or accepted single-student checkpoint.**

E122 taught a stopping gate using an explicit terminal flag. E123 deletes that flag, adds two witnesses per graph node (answer IDs, confidence scores, witness-source identities), and trains a new MLP to decide among `CONTINUE`, `ANSWER`, `INSUFFICIENT`, `CONFLICT`. It uses the previously trained frozen E121 graph-row scorer and the saved E119 learned root representations. The outer hop loop is still written in Python. The correct answer/value is never provided at inference; the witness reports are.

Two independent witness sources agreeing with each other and having confidence >=0.70 constitute answer support in this synthetic world. If both are confident and disagree, the answer is ambiguous. Duplicates from the same witness source must **not** count as independent confirmation. If no supported answer and no usable matching link exists, abstain as `INSUFFICIENT`. This is a deliberately synthetic oracle, not a model of real-world evidence reliability.

## Run from extracted ZIP root

Requires Python 3.13, PyTorch 2.10, NumPy, pytest (no GPU). The archive contains the exact ancestor checkpoints and E123 saved states for seeds 1301–1303.

```bash
cd mentra_e123
python e123_predict.py --mode answer --depth 5 --nodes 24
python e123_predict.py --mode witness_conflict --depth 5 --nodes 24
python e123_predict.py --mode duplicate --depth 5 --nodes 24
cd ..
python -m pytest -q mentra_e119/test_e119_relations.py mentra_e120/test_e120_learned_join.py mentra_e121/test_e121_multihop.py mentra_e122/test_e122_unknown_stop.py mentra_e123/test_e123_evidence.py
```

The example CLI prints the actual neural prediction first, then a **diagnostic-only** oracle comparison; the diagnostic answer is NOT supplied to the network. These are illustrative synthetic examples, not a heldout exam. `e123_predict.py` accepts `--seed`, `--graph-seed`, `--near-threshold`, etc.

To reproduce the E123 seed 1301 new weights (may overwrite this experiment's file with identical weights):

```bash
cd mentra_e123
python -c "import e123_evidence_stop as E; E.train(1301)"
```

To re-evaluate all saved weights and controls from the extraction (longer):

```bash
python EVALUATE_SAVED.py
python E123_CONTROLS.py
python BUILD_REPORT.py
```

## Results (3 saved seeds)

| Heldout exam | New neural E123 | Deterministic feature rule |
|---|---:|---:|
| New alias IDs, 1–3 hops | 1,504/1,512 | 1,512/1,512 |
| Heldout parent groups, 4–6 hops | 1,500/1,512 | 1,512/1,512 |
| 48 nodes, 7–10 hops | 1,130/1,134 | 1,134/1,134 |
| Borderline witness scores, 4–8 hops | **979/1,134** | **1,131/1,134** |

Scores require correct **ending node**, class and answer. They are synthetic graph cases, with repeated E119 root categories across new graph episodes, not independent new vocabulary facts. On 504 additional cases E123 got 502/504; remove witness features 294/504, remove graph features 0/504, untrained network 0/504, frozen E122 gate with terminal flags zeroed 294/504, exact graph oracle 504/504. Separately generated 96-node stress: 621/630 vs perfect deterministic rule. Post-hoc controls are NOT independently sealed tests.

Counterfactual answer relabeling 237/240; answer→contradiction 239/240; repeat both reports from same source only **92/186**; weaken one report 116/186; delete necessary link 240/240; add conflicting link 228/240. Some source collapse/weak cases have no oracle termination within safety limit, so their denominator is 186, not 240. The failures expose a serious weak spot: unlearning trust in duplicated/weak corroboration.

**Main finding:** E123 can learn a useful structured local policy without being given a terminal flag, but still fails near confidence boundaries and has **no advantage over an exact handcrafted matching rule**. The threshold .70, witness independence format and outer hop loop were engineered. No natural-language understanding or autonomous discovery of logic is demonstrated.

## Provenance and caution

Every saved new gate was trained locally, each with **3,364 trainable parameters**, while genuine saved E119–E122 checkpoints remained frozen. The E106 surrogate ancestry is not the missing original E105 Academy checkpoint. Output weights are in `results/seed_*.pt`. GitHub branch is a draft research-only PR stacked on E122; do not merge/promote without independent review and full repository gates. GitHub Actions not verified.

See `RESEARCH_REPORT.md`, `TASK.md`, `results/aggregate.json` and per-seed errors for exact methodological limitations.