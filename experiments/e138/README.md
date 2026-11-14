# E138 — Self-supervised relation alignment from co-observed sentences

**Research draft: NOT QUALIFIED; DO NOT MERGE.** Separate from official Mentra Academy and all earlier experiment checkpoints.

Start with `REPORT.md`. Precommit in `PROTOCOL.md`; auxiliary control plans in `POSTHOC_AUDIT_PLAN.md` and `NEGATION_AUDIT_PLAN.md`.

## Reproduce (CPU; Python with torch, numpy, scikit-learn, pytest)

```bash
python e138.py --steps 800 --seeds 17 29 41
python posthoc_audit.py
python negation_audit.py
python random_baseline.py
pytest -q test_e138.py
python verify_repro.py
```

The run creates binary `neural_{17,29,41}.pt` checkpoints, `neural_shuffled_17.pt`, `RESULTS.json`, `SUMMARY.json`, `AUDIT.json`, `NEGATION_AUDIT.json`, and `RANDOM_BASELINE.json`. The complete ZIP includes all binaries, raw trial rankings, and logs. Binary checkpoints aren't part of the GitHub PR, to keep code review lightweight.

**Main finding:** neural co-view representations matched familiar paraphrases across new entity names at 99.7–100%, but a deterministic graph of which phrases co-occurred did 100% without learning weights. Entirely new lexical paraphrases collapsed to 10–25%. The training event grouping and entity normalization were supplied by the program, not discovered by the learner. This isn't general language understanding.