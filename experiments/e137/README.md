# E137 — Raw-text reusable-pattern induction (research draft)

The detector receives raw synthetic sentences, induces interchangeable word slots and repeating n-gram motifs, then compares evidence signatures to classify invented entities. It does **not** receive canonical fact IDs (unlike E136); however it is an **algorithmic/statistical research prototype, not a neural learner**, and the grammar has a strong `ENTITY FACT` regularity. Known category anchors enter only evaluation.

## Run

```bash
python e137.py --worlds 12
python posthoc_prune.py
python style_stress.py
python -m pytest -q test_e137.py
python verify_repro.py
```

Prerecorded first protocol: `PROTOCOL.md`. The original failed method is preserved; the one post-hoc redundancy correction and its fresh-world results appear in `EXPLORATORY_AMENDMENT.md`, `POSTHOC_SUMMARY.json`. A frozen stylistic stress plan appears in `STYLE_STRESS_PLAN.md`.

### Overview
- Primary **FAILED**: induced motifs 197/288; unigram baseline 271/288.
- Redundancy pruning (post-hoc), fresh generator worlds: **273/288**, equal to raw unigram.
- Altered writing style: pruned motifs **194/288**, far below unigram **266/288**.
- No acceptance criteria met, no Academy learner affected. Exact data and evidence: `REPORT.md`, `SUMMARY.json`, `POSTHOC_SUMMARY.json`, `STYLE_STRESS_SUMMARY.json`, and companion ZIP.