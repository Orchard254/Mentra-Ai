# Mentra E93 — Learn ordered composition, freeze, then reuse it

**Exploratory study; official Mentra F1/CODE, F2/COPY and N2.1 untouched.**
**Verdict: Stage 1 + Stage 2 PASS; zero-shot recursion FAIL; transfer advantage PARTIAL.**

## Question and method

Can a learner (1) acquire 26 labeled symbol representations, freeze them, (2) infer an ordered composition mapping from labeled input/output examples **without any operation-name label**, freeze that learned neural module, and (3) use the frozen module to learn four-letter combinations more efficiently?

- **Stage 1 — alphabet:** Train a 16-dimensional embedding and 26-way classifier for the 26 labeled letters. Verify 26/26, fingerprint and freeze every parameter.
- **Stage 2 — learn relational mapping:** Train a neural pointer network (2,801 new weights) using only examples such as A,M → AM. It gets **neither a JOIN label nor target source-index labels**. All 26 symbols are known; use 460 of 676 ordered symbol pairs for training, 100 for development and 116 held-out pairs for final evaluation. Train 250 updates; fingerprint/freeze the learned module.
- **Stage 2 recursive challenge:** Without training or altering any weights, present two 2-letter chunks and request a four-character output on 200 unseen chunk combinations per seed. E.g. MA + MA → MAMA.
- **Stage 3 — incremental adapter:** Train only a new **729-weight residual adapter** over frozen Stage 2, using 72 new labeled 2+2 examples and 350 optimization updates. Evaluate on the same 200 held-out 2+2 combinations; freeze the adapter after passing the 95% threshold. Compare with a **2,801-weight scratch composer** given the same frozen symbols, same 72 labeled examples and same 350 updates but **no frozen JOIN**.
- **Matched labeled-budget controls:** 4, 8, 16, 32, 72 four-letter training examples. Both models receive identical examples and 120 optimization updates. All five budgets are reported, not cherry-picked.
- **Reverse-orientation control:** Supply A,M → MA labels, rather than A,M → AM, to the *same composer architecture*. It successfully learns the opposite orientation on 116 held-out pairs per seed. The output order is therefore not just hardcoded as left-to-right concatenation.

**Architectural limitation:** the pointer/copy model is *built to copy* symbols, receives explicit input positions, segment lengths, and the correct total output length, and predicts where to copy from. The rule's source positions and order are learned from labels, but this is **not unconstrained operation discovery**. No new persistent neurons are allocated for each generated string, and no autonomous learning or unbounded search occurs.

## Local CPU results (five seeds)

| Seed | New 1+1 pairs (n=116) | Frozen JOIN, zero-shot 2+2 (n=200) | JOIN + new adapter 2+2 | Scratch 2+2 |
|---|---:|---:|---:|---:|
| 20261113 | 100% | 3.5% | 100% | 100% |
| 20261114 | 100% | 0.5% | 100% | 100% |
| 20261115 | 100% | 12.0% | 100% | 100% |
| 20261116 | 100% | 0.0% | 100% | 100% |
| 20261117 | 100% | 51.5% | 100% | 100% |
| **Mean** | **100%** | **13.5%** | **100%** | **100%** |

On the independent reversed-label control, the same model architecture also achieved **100% held-out reversed-pair accuracy** across all five seeds.

### More revealing: matched 120-update training budgets

| New labeled 2+2 examples | Frozen JOIN + adapter | Scratch without JOIN |
|---|---:|---:|
| 4 | **24.3%** | 4.7% |
| 8 | **47.7%** | 38.9% |
| 16 | 94.6% | **96.4%** |
| 32 | 98.6% | **100.0%** |
| 72 | 100.0% | 100.0% |

The adapter with only **4** examples beats scratch on all five seeds, but its accuracy is still low. By 16+ examples scratch is comparable or better. The adapter trains **729 new parameters** rather than **2,801** (~74% fewer new trainable parameters), but the old frozen JOIN still occupies memory and incurred previous training cost: this **does not prove lower total computation or storage**.

For seed 20261113, MA + MA was predicted as **MAAA** by the frozen 1+1 model alone (wrong); after the stage-3 adapter it predicted **MAMA** (correct). Scratch also predicted MAMA.

## Gates and interpretation

- **PASS:** 26 labeled letters recognized, frozen; original weights unchanged throughout subsequent stages.
- **PASS:** 1+1 relational copying inferred from labeled outcomes; 116/116 unseen ordered pairs correct in each seed, with no JOIN operation label supplied.
- **FAIL:** Pure 2+2 zero-shot recursive reuse of that same learned operator. Average only **13.5%**, versus 95% gate.
- **PARTIAL:** A small additive stage-3 adapter learns the larger task with frozen old weights. It performs better with very few labels, but not consistently across budgets. Scratch reaches the same 100% final accuracy.
- **NOT TESTED:** independent discovery of which problem to investigate, actual persistent neuron construction, arbitrary-length recursive representations, long task chains, or the official Mentra retention/generalization gates.

Crucially, the system's input representation uses distinct left/right slots and a provided output length. This structural bias makes some copying tasks easy but makes **recursive generalization difficult**. We should not call it a new general-purpose JOIN neuron or a universal learning breakthrough.

**Six focused local pytest tests passed.** No full-repository test-suite or hosted CI pass has been established; GitHub Actions credits may prevent hosted runs. This branch and draft PR must remain unmerged.

## Reproduce

From the repository root, using Python + PyTorch:

\`\`\`bash
python experiments/emergent_composition_e93.py --seeds 20261113 20261114 20261115 20261116 20261117 --output e93_five_seed_results.json --extra-controls
python -m pytest tests/experimental/test_emergent_composition_e93.py -q
\`\`\`

## Next gate

Experiment with representations where a neural composition **output is of the same type as its inputs**. Test 1+1 → 2+2 → 4+4 with **no retraining and no hardcoded string concatenation**, plus reversed and non-join rule controls. Report retention, exact generalization, number of new weights, labeled examples and total training/inference cost. Do not promote E93 as an accepted foundation.
