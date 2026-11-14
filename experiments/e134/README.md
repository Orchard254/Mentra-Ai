# E134 — Animal-list retrieval diagnostic (no training)

The user proposed asking Mentra to list animals. The *actual* E132/E133 architectures are single-token masked-word neural predictors, **not** instruction-following or list-generating models. E134 therefore probes the closest supported operation: retrieving an entity in `the [MASK] is a type of animal` from the **entire saved 63-word vocabulary**. These top-k rankings are *not* an original generative list.

Run with Python 3.13, PyTorch, NumPy and scikit-learn:

```bash
python run_probe.py
python diagnose.py
python -m pytest -q test_probe.py
```

The downloadable archive includes exact E133 parent models (and E132 parents) under `e133_parent/`. Alternatively set `MENTRA_E133_DIR` to the extracted E133 checkpoint directory. The repository only stores source/result JSON, not model binaries.

Input instruction `give me a list of animals` contains 4 words outside the fixed learned lexicon. There is no decoder for multiple output tokens and no mechanism for interpreting the imperative. Thus a faithful literal request cannot be evaluated without a new language-instruction/list-generation capability. Do not confuse a masked-slot top-k diagnostic with actual list generation.