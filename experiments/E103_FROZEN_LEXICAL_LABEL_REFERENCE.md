# Mentra Experiment E103 — Word labels first; frozen representation reused by a new sentence learner

**Status: exploratory partial success, strict 100%-mastery FAIL. No official checkpoint changed.**

## User hypothesis

Start with the real saved E94 **alphabet + JOIN** network, which should remain frozen. Train a word-category learner on a list of labeled nouns and verbs. Once that list reaches 100% recall, freeze those newly learned lexical weights as a reference. Teach a separate sentence model to identify noun/verb grammatical roles. Compare frozen labeled word knowledge, frozen random word representations, frozen incorrectly labeled knowledge, and unfrozen word learning. Examine whether the old skill is preserved and whether new skills benefit.

**This experiment does not create a dedicated neuron per word.** It learns a **shared 32-dimensional word representation** and a supervised **two-output category head** (noun/verb). The categories are teacher-provided, not spontaneously discovered.

## What the network saw

* Five restored seed-specific E94 alphabet/JOIN checkpoints from saved E101 files; they were never modified. The JOIN module genuinely reconstructed input words before downstream networks processed them. **One seed (20261115) made 46 word reconstruction errors**; those distorted reconstructions were used as outputs, not secretly replaced with true spellings.
* Word stage: 69 exclusively noun-labeled words plus 82 exclusively verb-labeled words. The list-based lexical learner trained on **151 labeled words**, reached **151/151** on those same taught words in each of five seeds, then was frozen as the main experimental treatment. **This is training recall, not an independent graduation exam.** It does not imply that these words have only one part of speech in ordinary English.
* Sentence stage: a new trainable bidirectional GRU + classifier; **720** labeled sentence cases and **300** development cases per seed. Trained on **48** previously taught list words and **6** previously untaught words that can be both nouns and verbs. No held-out exam was used for model selection. Three control conditions received identical supervised sentence training and identical initial context module weights.
* Held-out exams: **515** sentence cases built from the **103 word-list items that had never occurred in sentence training**, **240** new-template cases involving sentence-trained list words, **60** cases with **6 completely untaught ambiguous words**, plus **16 manually authored sentences where a word's role contradicts its earlier one-label word-list category**.
* All source E94 alphabet and JOIN weights frozen, SHA-256 fingerprints and original checkpoint file hashes verified unchanged. Each of five seeds produced a recoverable model per condition. The plastic treatment permits word encoder/category head updates to quantify interference.

## Five-seed results (2,575 known-list heldout sentence decisions)

| Teaching method for word representations | New sentences with word-list items unseen during sentence training | Older word-list accuracy after sentence training | Novel ambiguous-word sentence exam | Opposite grammatical role exam |
| --- | ---: | ---: | ---: | ---: |
| **Correct noun/verb list, then freeze word learner** | **97.67% (2,515/2,575)** | **100% (755/755)** | 50.67% (152/300) | **1.25% (1/80)** |
| Frozen random word learner | 64.47% | 49.54% | 65.67% | 75.00% |
| Frozen learner trained on shuffled word labels | 71.38% | 52.05% | 71.33% | 65.00% |
| Correct word list, then allow word learner to change | 78.41% | **84.90% (641/755)** | 60.33% | 42.50% |

**Why the big 97.67% result is not grammar mastery:** the **standalone frozen word-category classifier scored 100%** on exactly those same 2,575 test target words without any sentence interpretation. They had each been taught one label, so their assigned label can simply be retrieved. The context learner scored slightly *worse* than that label-only baseline.

### Accuracy by independent run on the new-sentence exam

| Seed | Frozen labeled words | Random frozen | Shuffled frozen | Plastic labeled words |
|---|---:|---:|---:|---:|
| 20261113 | 99.61% | 70.10% | 71.65% | 81.36% |
| 20261114 | 100.00% | 49.32% | 67.57% | 61.55% |
| 20261115 | 100.00% | 58.83% | 76.70% | 86.02% |
| 20261116 | 100.00% | 80.58% | 54.17% | 82.91% |
| 20261117 | 88.74% | 63.50% | 86.80% | 80.19% |

Four of five seeds exceeded 95% on the new-sentence test; **one seed failed**. The central ambiguous and counterfactual tests fail badly, so no stage qualifies for full graduation or merger.

### The decisive wrong answers

These are **actual saved predictions of seed 20261113**, not hypothetical illustrations:

| Sentence | Label in word list | Correct sentence role | Model answered | Noun probability |
|---|---|---|---|---:|
| We **bottle** the juice. | Noun | Verb | **Noun** | 80.68% |
| They **pocket** the coins. | Noun | Verb | **Noun** | 68.10% |
| We **bridge** the gap. | Noun | Verb | **Noun** | 87.65% |
| We **garden** today. | Noun | Verb | **Noun** | 90.80% |
| The **whisper** was quiet. | Verb | Noun | **Noun** | 54.25% |
| A **laugh** surprised us. | Verb | Noun | **Verb** | 4.69% |

The frozen word category head's label for `bottle` stays noun with probability rounded to **100%**. It isn't a permanent truth about the word; that reflects its one-label training. Across all five seeds, the frozen treatment got **only 1/80 counterfactual roles correct**, and only **152/300** novel ambiguous-word roles correct. The label anchoring is *too strong* in those contexts.

## Conclusions

1. **Supported:** Training a shared word-label representation and keeping it frozen offers a strong stable reference for reusing category labels. Correctly labeled lexical learning consistently beats the frozen random and shuffled-label controls on the known-word sentence exam.
2. **Supported:** Unfreezing the word learner during sentence training can cause destructive interference: average previously mastered word-list recall falls from **100% to 84.90%**. The original alphabet/JOIN checkpoints remain intact regardless.
3. **Not supported:** The new sentence learner does not yet reliably override learned lexical labels when the same word changes grammatical role. It also underperforms a simple label lookup on fixed-category known-word test cases.
4. **Not supported:** Recognition of unfamiliar concepts, semantic understanding, formation of one neuron per object, universal no-rehearsal continual learning, or a fully solved catastrophic forgetting problem.
5. **Next controlled study:** Teach a **role-compatibility relationship** (word can have several possible POS labels, plus syntax-based selection) without overwriting prior word knowledge. Compare to an explicit context-only baseline, and test on a sealed set of human-reviewed grammatical role changes. Do not expand the number of nouns simply to hide the current error.

## Limitations and controls

The corpus is small and synthetic. Many of the 151 selected words can have other grammatical roles in real English. The sentence/lexicon separation is designed to isolate word-list transfer, and therefore permits label lookup to solve the easy exam. Contextual stage models shared initialization and training budgets but had different pretrained representations. The counterfactual exam was explicitly constructed to test the overcommitment failure and is not an independently sealed benchmark. The reconstruction error in E94 seed 20261115 remains unresolved. The stage-1 100% was measured on training items and is not proof of independent validation.

**No official Mentra mainline, existing PR, or accepted model was changed.** All new training and checkpoints are contained in experiment files. **11 focused tests passed locally**, no complete-repository CI verified.

## Reproduce

After obtaining the experiment package with original E101 source checkpoint files:

```bash
python e103_category_before_context.py --source source_checkpoints --out results --lexsteps 350 --contextsteps 230 --seeds 20261113 20261114 20261115 20261116 20261117
python aggregate_e103.py
python extract_examples.py
python -m pytest test_e103.py -q
```

The standalone script assumes `/mnt/data/mentra_e101` by default in this archived environment; pass `--source` explicitly elsewhere. The aggregation script reads `results` and `results_remain` directories as used by the interrupted five-seed archival run. To aggregate a single-directory full rerun, put all five per-seed JSON results under `results` and leave `results_remain` empty.