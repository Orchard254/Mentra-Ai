# Mentra E131 — genuine E129 retention-aware learning (research only)

**Not qualified.** Replay improved shifted utility without a material old-family utility drop, but introduced six more wrong copying assertions on familiar-family retention probes. See `REPORT.md` and full `results/RESULTS.json`.

Parent checkpoint source is the original `mentra_e130_authentic_feedback.zip` alongside `e131/` in this distribution. Extract it into `parent/`, then run:

```bash
python e131/e131_retention.py
python -m pytest -q e131/test_e131_retention.py
```

`E131_PARENT_DIR=/your/extracted/parent` can override the default. This retrains E131 children (never overwrites `parent`). Outputs are deterministic given the pinned Python/PyTorch/NumPy environment used in the study; model hashes verified using separate clean extraction. Test only with trusted archives because model checkpoints are serialized files. See committed pre-training GitHub `experiments/e131/PROTOCOL.md` (commit `ddac82e91368b87834d9bb6ed29580d8920d6b53`).