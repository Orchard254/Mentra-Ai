# E106 — Frozen-source word recognition (surrogate, **not E105 continuation**)

This exploratory run was prompted by the request to train a word recognizer while retaining frozen old knowledge. The full `mentra_experiment_105.zip` archive and its exact ten saved neural checkpoints are **not available in this session or the current GitHub E105 PR**. Therefore **no saved E105 weights were loaded or updated**; the E106 result **must not** be presented as a continuation of E105 or an official Mentra Academy graduation.

## Experimental question

Can a newly trained word encoder be frozen after learning word identities, while a separately added recognition head learns to identify intact and corrupted words and to reject words not in the taught vocabulary? Does this beat a simple edit-distance baseline?

## Exact procedure

1. Use the hard-coded, deduplicated list of common English spellings in `experiment.py` without POS, noun/verb, meaning or teacher labels; IDs and known-versus-unknown partition are generated algorithmically from word strings.
2. Fixed seed 12345 partitions **110 known words**, **35 unknown training negatives**, **25 reserved unknown words (not used for optimization)**, **67 unseen unknown final words**. Known words are repeated in all recognition tests, so this is *closed-vocabulary* accuracy.
3. Stage 1: train word encoder+original classification head from a fresh random initialization on clean word→ID self-supervision; **300 optimizer updates**. Verify **110/110** recognition, fingerprint the complete frozen Stage 1 and set `requires_grad=False` for every source parameter.
4. Stage 2: new head learns from self-generated intact, single-letter-deleted, single-letter-replaced, adjacent-transposed known words and explicit OOV negative samples; **350 updates**, and original Stage 1 embedding/classifier receive **zero optimizer updates**. Separate loss on the new trainable head only.
5. Evaluate without training on a fresh deterministic manipulation of the known words and on 67 untouched unknown words. Exact noisy spellings are **not guaranteed disjoint** from stochastic stage-2 augmentation; the result is developmental, not an independently sealed final evaluation. Test reversed inputs without teaching reverse, to expose limitation.
6. Compare with a fixed edit-distance recognizer (one-edit maximum, unique minimal word match, otherwise UNKNOWN). Evaluate baseline on **the exact same generated probes** as neural test.
7. Save source checkpoint, head checkpoint, SHA-256 parameter fingerprint, and all errors; reload both and check exact evaluation equality.

Run:

```bash
python -m pytest test_experiment.py -q
python experiment.py --output results --stage1-steps 300 --stage2-steps 350 --seeds 1301 1302 1303
python predict.py pencil pncil garden --checkpoints results --seed 1301
```

Requires Python 3.10+, PyTorch and pytest. CPU-only; no paid service or external pretrained model. Verify `results/summary.json` and each seed's results. There is no independent sealed exam or full repo CI claim. The inference helper loads saved weights with strict shapes and SHA-256 provenance checks and performs no training. Model confidence is **uncalibrated** and must not be treated as a reliable probability of correctness.

## Results (3 seeds)

| Heldout probe | Neural mean | Edit-distance baseline mean |
|---|---:|---:|
| Known clean word | 100.0% | 100.0% |
| One missing letter | 96.4% | 99.4% |
| One substituted letter | 96.7% | 100.0% |
| Adjacent swap | 98.5% | 2.4% |
| Reverse input | 3.0% | 0.0% |
| OOV rejection | 52.7% | 94.0% |

**Verdict: partial success / no promotion.** Training a separate recognition head preserved prior frozen weights, but the neural model is markedly worse than a simple string baseline at rejecting truly unseen spellings. We do not know whether frozen E105 word representations would exhibit the same behavior. Need real E105 archive and exact hash-manifest verification before true continuation.

## Safety and integrity

- Research-only; not on the official F0→F1→F2→F3→F4→K0→K1→K2 training lineage. Official stages and prior checkpoints unchanged.
- This small memorization task has internally derived IDs and OOV supervision, despite the lack of noun/verb labels. It does not teach meaning, unseen-word definitions, reading in natural paragraphs, independent word segmentation, phonetics or continuous learning.
- One optimizer step and time count are saved per seed; this is an exploratory development dataset, not a protected final exam.
- The E105 PR remains draft and should not be merged on the strength of this result.