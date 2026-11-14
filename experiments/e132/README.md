# Mentra E132 — Foundation pattern discovery

**Research-only result, not qualified and not part of official Academy Mentra.**

This experiment tests the user's hypothesis that repeated sentence observations can form reusable word/context representations, then support missing-word prediction and a tentative transfer of category knowledge. It includes a neural self-supervised masked-word predictor, learned-embedding read-only working memory, lexical retrieval and local n-gram baselines, and a hand-programmed shared-property control. Nothing is merged into the official student; no actual trainable neurons are dynamically allocated.

## Reproduce

From this directory (Python 3.11+, CPU PyTorch, NumPy, scikit-learn and pytest):

```bash
python e132_foundation.py --steps 450
python e132_working_memory.py
python diagnose.py
python -m pytest -q test_e132.py
```

The saved binaries `seed_130{1,2,3}_neural.pt` reproduce exactly under the included protocol: see `CLEAN_TRAIN.log` and `CLEAN_TEST.log`. Scientific result in `REPORT.md` and `RESULTS_SUMMARY.json`; per-seed details in `RESULTS.json`, `RESULTS_MEMORY.json`, `DIAGNOSIS.json`.

The original grammar-flawed run is archived under `first_run_grammar_flaw/` and is **not** counted as the final experimental result. `PROTOCOL_AMENDMENT.md` was committed before the corrected rerun.