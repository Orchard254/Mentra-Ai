# Mentra E135 — Context evidence decomposition and pruning (research draft)

Scientific report: `REPORT.md`. Protocol was committed before any training under `PROTOCOL.md`. A standalone synthetic experiment, **not official Mentra Academy F1**, using independent neural weights.

Run `python e135_experiment.py --steps 1600 --seeds 41,42,43` to regenerate six PyTorch evidence selectors and `RESULTS.json`. Then run `python diagnose.py` and `python evidence_ablation.py` for no-training failure audits, `pytest -q test_e135.py`, and `python verify_repro.py` after creating a clean `reproduction/` rerun. Requirements: Python, torch, numpy, pytest.

The project explores whether learned evidence rankings can remove irrelevant context before category-to-member retrieval. **It does not implement free-form list generation, unsupervised concept birth, multi-step reasoning, or full semantic understanding.** Known-template results are positive; unfamiliar paraphrases and misleading distractors expose major failures. All trained checkpoint binaries are distributed only in the companion ZIP.