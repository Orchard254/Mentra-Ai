# E136: Second-pass relational consolidation (research draft)

**Result:** neural cross-observation training improved hidden category retrieval compared with single-observation learning, but **failed the preregistered qualification gate**, because shuffled-pair training improved nearly as much; simple non-neural fact-overlap still won.

- Study isolated the proposed second learning phase: first store/recognize observations, then compare multiple observations and adjust provisional feature embeddings when facts repeatedly co-occur.
- **Important limitation:** E136's model was given a **programmed mapping** from generated sentences to `(entity, relationship/property)` identifiers. It did **not** read unrestricted sentence wording, discover letters, learn a parser, generate language, create neurons dynamically, or infer a natural-language relation such as `type of`.
- Models were trained **without any hidden-entity class labels**. Two labelled anchor entities per class were used only for class-prototype readout after training.
- Synthetic 12 worlds × 3 seeds, 224 facts/world, 4 classes × 8 entities/class, 6 hidden entity members/class and 2 anchors.
- Main result: consolidated **817/864 = 94.56%**, observation-only **727/864 = 84.14%**, extra single-fact training **737/864 = 85.30%**, shuffled pairs **784/864 = 90.74%**, Jaccard and weighted overlap **834/864 = 96.53%**.
- Pretraining protocol: `PROTOCOL.md` committed at `7e7172ea89fcb7f3a36bcad85e316cf0976cdd36` before any training. `PROTOCOL_AMENDMENT.md` documents a grammar-only correction committed at `c82416c965c4864a4c82b6bb7ea271114f8aa997` before the final rerun; initial A0 results preserved in complete ZIP.
- `e136_experiment.py` reproducibly trains from scratch; `diagnose.py` is post-primary analysis; `verify_repro.py` checks identical checkpoint binaries/results on a second complete rerun; `test_e136.py` contains focused tests.
- Full ZIP includes raw 4.8-MB `RESULTS.json` including every observation and prediction, the flawed initial experiment (clearly marked), saved representative PyTorch checkpoints, SHA256 manifest, code, report, tests and logs. Checkpoints are omitted from GitHub.

**Disposition:** Draft only. No Academy qualification, no merge to main, no claim of understanding or resolved catastrophic forgetting.