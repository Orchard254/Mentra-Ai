# Mentra E115 — learned feedback on old cross-skill corrections (experimental)

Two new neural gates (a 1,922-parameter two-stage gate and a 401-parameter direct-acceptance gate) learn from corrected vs damaged outputs. All 149,039 E106→E114 *surrogate* parent weights per run are frozen. Neither learned gate fixes the two genuine historical reversal mistakes; E113's fixed rule still wins on that criterion.

## What it does

The frozen E109 reverse model makes a word output; frozen E112 known-word memory optionally suggests a one-letter correction via E113's **hand-coded** candidate search. The new small model learns whether to ask for/accept suggestions using verified training outcomes. The target is *never passed into inference*.

One direct-feedback model scored **446/468** on held-out familiar-word tests containing E109-sampled induced errors, versus E114 learned **382/468**, E113 fixed **457/468**. In new OOV tests neither E115 variant damaged a correct item. **But natural old reversal errors remained.** This is an experimental failure on the primary goal, with a secondary improvement in learned feedback routing.

### Reproduce locally (after extracting the full E115 ZIP)

Requires Python 3.13, PyTorch (CPU), numpy, cmudict, pytest (and dependencies for E111/E112 inherited modules such as scikit-learn). Run commands from the root containing the `mentra_e106` through `mentra_e115` folders:

```bash
cd mentra_e115
python -m pytest -q test_e115_feedback.py
python e115_predict.py elppa --seed 1301
python e115_predict.py noitarepsaxe --seed 1302
python e115_feedback_gate.py --seed 1301
python e115_direct_feedback.py --seed 1301
python BUILD_REPORT.py
python e115_new_confirmation.py
```

Prediction using the saved E115 model on `noitarepsaxe` honestly stays `eaasperation` (not corrected); the frozen E112 memory proposes `exasperation` but this gate rejects it. E113 fixed still corrects that case.

### Files

- `e115_feedback_gate.py`: train/evaluate 1,922-parameter ask + accept feedback gate.
- `e115_direct_feedback.py`: train/evaluate 401-parameter direct candidate classifier.
- `e115_new_confirmation.py`: extra OOV / one-edit bank near-miss exam, disjoint word identities.
- `e115_predict.py`: real saved checkpoint inference with no target labels.
- `test_e115_feedback.py`: frozen-parent, gate-training, split, no-target-leak, saved checkpoint and regression tests.
- `results/seed_*/feedback_gate.pt` and `results_direct/seed_*/direct_feedback.pt`: real trained new neural weights for three separate research seeds.
- `results*/seed_*/report.json`, `summary.json`, `new_confirmation*.json`: exact per-case and aggregate evidence.
- `TASK.md`, `RESEARCH_REPORT.md`, `TEST.log`, `E115_SHA256_MANIFEST.json`: protocol and integrity.

### Critical caveats

- Original E105 learned binary checkpoints are **not available**. This builds on a separate E106 surrogate, NOT a single accepted student or an officially qualified Mentra Academy checkpoint.
- Labels for help-feedback come from known true answers; all heldout *gate* words are new to the new gate, but the frozen E112 already knows every known-word-bank answer.
- Dominant errors were synthetic one-token substitutions drawn from frozen E109 distributions; do not equate with naturally generated errors.
- Previous E114 test outcomes were visible during E115 research. This is not a sealed external blind examination.
- No official model promotion, merge, hosted CI or automatic deployment.