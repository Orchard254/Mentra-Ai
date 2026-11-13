# Experiment E105 — Learn word identities from an unlabeled word list

**Status:** Executed locally, five seeds. Research only; no official Mentra weights or main branch changed.

## User-directed question

Can Mentra use its previously learned alphabet and JOIN representations to learn **word identities from only a list of word spellings**, before we tell it any categories such as noun or verb? After learning, freeze the new word representation and inspect its actual outputs.

## Inputs and architecture

- **Only supplied teaching data:** `words_unlabeled.txt`, 163 English word spellings, one per line. No POS labels, definitions, or sentences are supplied to the learner.
- **Existing foundation:** Exact five E101-exported E94 alphabet+JOIN checkpoint pairs, copied and SHA-256 guarded. Alphabet and JOIN parameters are frozen throughout.
- **Identity stage:** A new 48-dimensional trainable memory slot for **each** listed word (163 slots, 7,824 memory-vector parameters); shared character encoder, position-sensitive bidirectional GRU, and trainable spelling decoder (45,467 new trainable parameters total).
- **Learning signal:** The word's own spelling and its internally assigned list index are **self-supervised targets**. These are technically training targets; there are **no teacher-supplied grammatical labels**. Memory slots are allocated by the architecture, not spontaneously grown neurons.
- **Actual frozen JOIN input:** Both training and testing pass raw spelling through the original frozen E94 JOIN transducer before the new character encoder. One source checkpoint already mis-joins 35/163 listed words; failures are preserved, not repaired with secret labels.
- **Training variants:** 320 optimization steps each, same initial parameters and same listed words. `clean_only` sees intact word inputs. `self_denoise` also sees internally generated single-letter omissions and substitutions, trained to retrieve the matching original identity. One exact omission and substitution probe per listed word is excluded from augmentation training after JOIN preprocessing.
- **After training:** Freeze all word-identity parameters; save exact-state checkpoints. Re-examine using those frozen weights.

## Five-seed exact word-recovery examination

Each type has **815 attempts** (163 words × 5 seeds). These are *in-vocabulary* words. Clean inputs were in training; corruption variants follow familiar internally generated corruption families, so these numbers are **not** open-vocabulary generalization.

| Test | Clean-word-only learner | Self-denoising learner |
|---|---:|---:|
| Original word → exact original spelling | **815/815 = 100.0%** | **815/815 = 100.0%** |
| One missing letter → original spelling | **531/815 = 65.2%** | **803/815 = 98.5%** |
| One wrong letter → original spelling | **788/815 = 96.7%** | **809/815 = 99.3%** |
| Reversed input → original spelling | **61/815 = 7.5%** | **61/815 = 7.5%** |

The reversed-input examination was **not** taught. It tests recovery of the original word from reversed spelling; this system was not given an instruction interface to intentionally emit reversed words.

### Exact frozen-model outputs, seed 20261113, self-denoising arm

| Input | Returned spelling | Interpretation |
|---|---|---|
| `pencil` | `pencil` | Known word identified |
| `pncil` | `pencil` | One missing letter restored |
| `peneil` | `pencil` | One substituted letter corrected |
| `licnep` | `laptop` | Fails reversed-input recovery |
| `garden` | `garden` | Known word identified |
| `garen` | `garden` | Missing letter restored |
| `nedrag` | `handbag` | Fails reversed-input recovery |
| `calculate` | `calculate` | Known word identified |
| `calcuate` | `calculate` | Missing letter restored |

## Preservation and failure analysis

Five original alphabet+JOIN source checkpoints are copied into `source_checkpoints/five_seed/`; their hashes matched before and after. All ten new learner checkpoints are saved separately and frozen after training; the old source files are never updated. **Seed 20261115's old JOIN mechanism corrupts 35 of these 163 words**, a known upstream failure. The word-identity learner can compensate for many source errors in the taught list; this does not imply the old JOIN stage is mastered.

**10 focused tests passed locally**, including reloading all ten checkpoints and verifying exact recovery of all 163 taught words, no grammatical labels in input, and source-checkpoint preservation. No full repository CI is claimed.

## Interpretation and caveats

This establishes that a *new, explicitly allocated associative word-memory module* can memorize and reconstruct known spellings using a protected symbol foundation without noun/verb supervision. It does **not** establish the meanings of words, the noun/verb distinction, recognition of arbitrary new vocabulary, an autonomously grown neuron, or general reversed-word understanding. Although the inputs are unlabeled, the experiment uses self-supervision from each word's original string and its internally generated identity index. A basic dictionary and edit-distance baseline might solve much of the correction task without neural learning; neural value and resource efficiency remain unproven.

### Reproduce

```bash
python e105_unlabeled_words.py --source source_checkpoints --output results --steps 320
python -m pytest test_e105.py -q
python predict_e105.py pncil garden garen licnep --seed 20261113 --arm self_denoise --checkpoints results
```

`torch` and `pytest` are required. The code imports only the bundled E94 transducer source; category-labeled E101/E102 training code is **not** used by this experiment. All inputs and outputs are saved in `results/E105_results.json` and `E105_PER_SEED.csv`.

**No merge or graduation authorized.**