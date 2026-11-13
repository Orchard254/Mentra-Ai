# Mentra Experiment #101 — Sentence patterns vs word-label references

**Status: research-only; foundational grammar stage FAILED the 100% validation requirement. No checkpoint promoted or merged.**

## Research question

Does learning many arrangements of shorter and longer noun/verb sentences help more than isolated noun/verb labels used as a reference? Can a frozen, previously taught grammatical capability resist interference when new vocabulary is learned?

## Method

1. **Rebuild E94 alphabet and JOIN model** for each of five seeds. Learn 26 symbol identities; teach 156 labeled 1+1 JOIN cases with 80 development and 440 held-out pairs. Then freeze alphabet and JOIN. This experiment *actually calls the frozen JOIN transducer* to reconstruct each downstream input word from two chunks, and encodes the result with frozen alphabet embeddings. Note this JOIN architecture has a strong monotone copy bias. Four seeds achieved 100% on held-out 1+1 JOIN; seed `20261115` achieved **93.18%**, causing **54 corrupted downstream word reconstructions**. All five are retained, including failure.
2. **Teach variable-length sentence patterns:** 30 stems (`paint`, `water`, `run`, etc.), each labeled as a noun and verb in synthetic templates ranging from **2 to 8 words**. Compare a 360-example sparse condition (6 templates each for NOUN and VERB) against a **1,080-example denser** condition (18 templates each). Both receive at most **400 neural optimizer updates**. Reserve **300 development** examples and a separate **300 held-out test** examples, with **entire template patterns withheld** from training. Stop and approve only at **100% accuracy on both training and development**; do not use test accuracy to select checkpoints.
3. **Save a recoverable grammar checkpoint whether graduated or not**, and preserve E94 symbols, JOIN, and the pregrammar baseline. **All five runs failed to reach 100% development accuracy**; therefore all following comparisons are explicitly **provisional**, not promotions.
4. **Teach isolated word-label examples only**: 69 noun-only labels, 82 verb-only labels, and 12 words labeled BOTH noun and verb (175 labels total); 240 optimizer updates. No sentences are used to train or tune the word-list head. Both branches start from *the same saved grammar weights and same label-head initialization*: (A) freeze all grammar weights, update only new lexical head; (B) allow grammar parameters to be trained during word-list instruction. **Only the word-encoder layer receives gradients in B**; neither the context GRU nor grammar head receives gradients because neither is used on the lexical-only forward pass. Alphabet and JOIN stay frozen in both.
5. Test retained old-sentence grammar accuracy and new sentence recognition with newly listed words in **five withheld sentence patterns**. We predeclare manual logit-fusion weights of `0`, `0.2`, `0.5` and `1.0`. **No test-tuned gate or emergent fusion rule is claimed.** The new-sentence exam contains 5 arrangements per noun-only word in noun roles, 5 per verb-only word in verb roles, and *both roles* for the 12 ambiguous words (total 875 examples per seed). This makes the isolated-label exam **label-consistent for exclusive words by construction**, an important limitation.

## Five-seed results

| Test | Mean exact accuracy |
|---|---:|
| Sparse patterns (360) → withheld grammar sentences | **66.00%** |
| Denser patterns (1,080) → withheld grammar sentences | **75.47%** |
| Dense training sentences | **98.30%** |
| Dense development sentences | **82.53%** |
| Unseen listed-word sentences, grammar alone before word-list training | **75.91%** |
| Old grammar exam after word-list learning, **grammar frozen** | **75.47%** (unchanged) |
| Old grammar exam after word-list learning, **word encoder plastic** | **67.87%** (decreased 7.60 points) |
| Listed-word exam, frozen grammar + 20% lexical-label logits | **81.67%** |
| Listed-word exam, plastic grammar + 20% lexical-label logits | **76.39%** |
| Listed-word exam, frozen grammar + 50% lexical-label logits | **88.27%** |
| Listed-word exam, isolated lexical head alone | **93.14%** |
| Noun-only + verb-only **isolated list items** | **100.00%** (151/151 every seed) |
| Dual-role isolated list items | **50.00%** (same word has contradictory role labels) |

**Strict grammar graduation gate: 0/5 seeds pass.** A 100% training score is not enough: four runs learned all 1,080 training sentences, but their performance on completely withheld sentence arrangements was substantially lower. Longer training on the identical training templates did not necessarily close the gap. The study therefore does **not** demonstrate general noun/verb understanding or a completed frozen grammar checkpoint.

**Different sources of benefit:** tripling pattern examples improved performance by **9.47 percentage points** at a matched optimizer-step budget. Adding isolated labels improved accuracy on our *label-consistent* new-word exam, but did not teach reliable grammatical role disambiguation. For the **12 dual-role words**, frozen grammar alone scored **72.33%**, and adding 20% label influence scored **72.67%**—a negligible difference. Using labels alone brought that dual-role score down to **50%**. For single-category words, 20% label fusion improved grammar-only results from **76.48% to 83.10%**. A fixed lookup-like label prior can help known single-category vocabulary without proving sentence comprehension.

## Per-run grammar retention

| Seed | JOIN 1+1 held-out | Dense training | Dense dev | Dense test before lists | Old test after frozen lists | Old test after plastic lists |
|---|---:|---:|---:|---:|---:|---:|
| 20261113 | 100% | 100% | 89.67% | 73.33% | 73.33% | 64.33% |
| 20261114 | 100% | 100% | 84.33% | 76.00% | 76.00% | 69.67% |
| 20261115 | **93.18%** | 99.91% | 80.33% | 79.67% | 79.67% | 67.33% |
| 20261116 | 100% | **91.57%** | 81.33% | 71.33% | 71.33% | 68.33% |
| 20261117 | 100% | 100% | 77.00% | 77.00% | 77.00% | 69.67% |

## Specific errors in label-anchored exam (frozen + 20% label prior)

| Sentence | Target | Expected | Predicted |
|---|---|---|---|
| Yesterday they found my hospital here | hospital | NOUN | VERB |
| Where is your lantern today | lantern | NOUN | VERB |
| We will hike again tomorrow | hike | VERB | NOUN |
| Where is your stamp today | stamp | NOUN | VERB |
| Sometimes we laugh with our friends | laugh | VERB | NOUN |

Predictions, per-seed breakdowns and weight checks are in `e101_five_seed_results.json`, `diagnostics.json`, and the per-seed JSON files in the ZIP.

## What the experiment does and does not support

- **Supported in this synthetic setup:** more diverse labeled sentence patterns can improve generalization at the same number of optimizer updates. A **frozen context learner** retains identical predictions, while adapting its shared word encoder on isolated lexical labels can reduce older contextual accuracy. The 151 isolated single-label words are learned from examples.
- **Not supported:** freezing as a cure for overfitting; 100% grammar mastery; universally improving contextual interpretation by labeling words; automatic acquisition of relational understanding; general catastrophic-forgetting solution; automatically discovered label-fusion mechanism. The unfrozen arm differs in number of trainable parameters, and the word-only test aligns category with contexts by construction. These are research controls, not full semantic tests.
- Note that familiar sentences were mostly **synthetic and occasionally semantically odd**; some supposed single-category English words can naturally also be used in another category. The lexical supervision deliberately simplifies that reality.
- **Research method limitation:** these template families and hyperparameters were iterated during development, so even the disjoint test is not a third-party blind benchmark.

## Preservation, reproducibility, and next gate

The experiment ZIP saves five foundation/JOIN backups, five pregrammar baselines, five prelex grammar checkpoints and both lexical-training branches per seed (25 `.pt` checkpoints), with original parameter fingerprints and full results. Weights of the foundation+JOIN and frozen controls were verified byte-for-byte unchanged. Eleven focused local tests passed with these checkpoints; hosted full-repo CI was not verified.

```bash
python experiments/e101_grammar_label_reference.py --seed 20261113 20261114 20261115 20261116 20261117 --steps 400 --lex-steps 240 --output e101_run
python experiments/e101_diagnostics.py --results-dir e101_run --output e101_diagnostics.json
MENTRA_E101_OUTPUT_DIR=e101_run python -m pytest tests/experimental/test_e101_grammar_label_reference.py -q
```

**Recommendation:** Keep the prelex grammar checkpoints recoverable, treat the frozen version as an *experimental control only*, and expand or redesign the sentence-pattern curriculum until **100% independent development accuracy** is reached. Then run a sealed third-party exam before formally freezing a graduated grammar skill. Continue to keep grammar-based role inference separate from lexical category priors for ambiguous words.