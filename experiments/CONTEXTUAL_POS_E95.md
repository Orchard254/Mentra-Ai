# E95 — Contextual noun/verb classification using frozen symbol knowledge

**Exploratory controlled study, scientific reliability gate FAILED.** This branch is stacked on E94; it must not be merged into official Mentra.

## Objective

Does learning sentence-level noun/verb roles from *labeled examples* benefit from Mentra's frozen alphabet and previously learned JOIN, or is it better to train new word representations? Words such as `paint`, `work`, `run` are deliberately assigned **both** grammatical roles depending on context. No permanent noun/verb label is given to each word.

## Experimental setup

- Reconstruct E94's frozen 26-letter foundation and JOIN model from the fixed seed 20261113. Confirm 26/26 identity labels, JOIN 440/440 withheld pairs, and SHA-256 unchanged during the new training. This checkpoint was freshly re-trained for the toy experiment, **not accepted official F1/CODE knowledge**.
- Use the frozen E94 transducer to assemble all **132** unique vocabulary tokens from primitive symbols, checking each is reconstructed exactly. **This does not add semantic information**: JOIN emits the same letters as the original spelling.
- New contextual learner: mean frozen letter embeddings per token → small feed-forward projection → bidirectional GRU → classify the **marked target word** as noun or verb from labeled sentence context. It is not full sentence POS tagging.
- Four methods with the same labels, sentences and 250 updates: pretrained frozen alphabet + context; random frozen alphabet + context; trainable alphabet + context; pretrained frozen alphabet with target word **only**.
- Match downstream classifier initialization across the embedding ablations. Select checkpoints by disjoint development data, not test labels.
- Five independent stage-3 seeds, 20261113–20261117. Each: **624 training examples** from 26 target stems and 24 syntactic templates; 64 development examples from eight other stems and 8 different frames; **64 final examples with eight new stems and 8 entirely unseen syntactic frames**. Supplementary tests on new stems/seen frames, seen stems/new frames and eight nonsense stems.
- Strict gate: >=95% on new words/new frames **for every seed** and no change to old weights; only promote/ freeze a new grammar capability if its independent validation passes.

## Results — new words AND new sentence structures

| Seed | Frozen learned letters + context | Frozen random letters + context | New trainable letters + context | Target only |
| --- | ---: | ---: | ---: | ---: |
| 20261113 | 59.4% | 70.3% | 71.9% | 50.0% |
| 20261114 | 65.6% | 57.8% | 60.9% | 50.0% |
| 20261115 | 59.4% | 71.9% | 73.4% | 50.0% |
| 20261116 | 56.3% | 79.7% | 100.0% | 50.0% |
| 20261117 | 56.3% | 57.8% | 57.8% | 50.0% |
| **Mean** | **59.4%** | **67.5%** | **72.8%** | **50.0%** |

Additional mean accuracies for the **frozen learned alphabet**: **78.8%** for unseen words in **known** syntactic frames; **59.7%** for known words in **unseen** frames; **59.7%** for unseen nonsense stems in unseen frames.

**Result:** Old frozen weights preserved; noun/verb discrimination above 50% chance on some contexts. But no model meets the 95% reliability gate in all seeds. The frozen alphabet was **not more useful than scratch** in the primary test; it scored 59.4% vs scratch's 72.8%. No new grammatical capability is accepted.

## Limitations (critical)

- Synthetic English sentence templates, sometimes semantically awkward; no human annotated corpus and no genuine semantic understanding or full POS tagging.
- 64 final sentence instances per seed, sharing only eight lexical targets and eight templates; this is **not** a broad linguistic benchmark.
- The prior frozen JOIN transducer mainly reconstructs spelling; it is not a rich word representation, so no causal evidence JOIN helps grammar.
- The baseline with trainable letters learns 416 additional embedding weights. Old frozen modules still consume memory/compute.
- One fixed E94 checkpoint is reused across seeds; the five seeds are only stage-3 repetitions, not independent language corpora or foundation retrainings.
- Initial exploratory pilot inspected held-out examples. Later fixed the ablation to match classifier weight initialization and reran; this is not a preregistered blind test.
- Full repo and GitHub Actions were not independently verified. **Six focused local pytest tests passed** against the locally packaged reproducible Python implementation.

## Code and reproducibility

Full Python source, tests, complete per-example reports, control results, and this protocol are contained in the **Experiment #95 downloadable ZIP delivered in the ChatGPT conversation**. This GitHub PR archives the scientific result; it does **not** yet contain the complete executable source, so it is *not independently runnable from the GitHub checkout alone*. Do not treat this as a code-complete PR.

The local implementation can be run from a checkout based on E94 after adding the Python files from the ZIP:

```bash
python experiments/contextual_pos_e95.py --seeds 20261113 20261114 20261115 20261116 20261117 --updates 250 --output e95_full_results.json
python -m pytest tests/experimental/test_contextual_pos_e95.py -q
```

## Scientific next step

Train **context-relevant transferable relational representations** rather than expect alphabet identity vectors to support grammar. Use an independent, human-annotated test with lexical and syntactic splits; preserve old weights, measure new weights/training cost, and only freeze the new skill after passing predeclared generalization and retention gates.
