# Mentra E125 — Learn common-origin groups from shared historical errors

E124 assumed a hidden metadata field had already identified which reports came from the same origin. **E125 removes that metadata from test-time inputs.** It trains a small neural `CopyNet` on earlier verified reporting histories to predict whether two reporters share an origin, clusters these pairwise estimates using a programmed union-find operation, and passes the inferred groups to the **frozen real E124 TrustNet**.

The headline is a **qualified success** on fresh synthetic source networks: E125 recovered 2,150/2,250 complete source partitions (95.56%). But a much simpler shared-error correlation threshold recovered **2,157/2,250** and did not require training a neural network. The learned model fares better on some short-history and imperfect-copying group tests; under common external misinformation, its failure rate rises dramatically.

**CRITICAL SCIENTIFIC BOUNDARY:** The simulator supplies source-origin labels **during E125 supervised training**, not inference. E125 does *not* discover provenance with no teacher, and it cannot infer the direction of copying. The feature extractor explicitly computes residual shared mistakes against separately verified historical truths; cluster transitivity is written in Python. This is narrow learned grouping, not autonomous lifelong learning or self-discovered semantic reasoning. Parents are the surrogate E106→E124 research lineage; canonical E105 checkpoint is missing.

## Reproduce after unzipping complete archive

From the extracted archive's root, install Python 3.13, PyTorch 2.10, NumPy, pytest and scikit-learn. CPU only.

```bash
python mentra_e125/e125_predict.py --seed 1301 --episode 17 --kind main
python mentra_e125/E125_CONTROLS.py
python -m pytest -q mentra_e119/test_e119_relations.py mentra_e120/test_e120_learned_join.py mentra_e121/test_e121_multihop.py mentra_e122/test_e122_unknown_stop.py mentra_e123/test_e123_evidence.py mentra_e124/test_e124_trust.py mentra_e125/test_e125_hidden_copies.py
python mentra_e125/e125_hidden_copies.py --seeds 1301 1302 1303 --steps 350 --train 1600 --dev 500 --test 750
```

Running the final command retrains E125's own checkpoints. All older weight files are read-only; archive source contains saved original E124 model checkpoints. Prediction output displays true origin IDs and truth **only after independent inference** as diagnostics, never to the detector.

## Complete-group accuracy across 3 seeds

| Synthetic heldout task | Number of networks | New E125 neural | Statistical shared-error correlation | Raw-agreement threshold |
|---|---:|---:|---:|---:|
| Ordinary 5-report networks, 48 verified history samples | 2250 | **2150 (95.56%)** | **2157 (95.87%)** | 2039 (90.62%) |
| Short 16-sample source histories | 1050 | **772 (73.52%)** | 733 (69.81%) | 754 (71.81%) |
| Copies sometimes disagree (75–88% copy fidelity) | 1050 | **659 (62.76%)** | 578 (55.05%) | 365 (34.76%) |
| Independently shared misleading events (25% frequency) | 1050 | **548 (52.19%)** | 602 (57.33%) | **812 (77.33%)** |
| Larger 7-reporter graphs (grouping only) | 1050 | **948 (90.29%)** | **954 (90.86%)** | 860 (81.90%) |

All sources in TEST are independently generated random source identities / reporting histories, but the same synthetic generator family. Test counts are distinct networks, with 3 independently trained model initializations; results are not an externally sealed benchmark.

## Does grouping improve frozen E124 answer decisions?

On 2,250 ordinary test decisions, utility (+1 correct, −3 wrong, +0.1 abstain) averaged across the three seeds:

| Source grouping input to frozen E124 | Utility |
|---|---:|
| Every reporter presumed independent | 0.18796 |
| Raw-agreement clustering | 0.23338 |
| Statistical error-correlation clustering | 0.24120 |
| **E125 neural clustering** | **0.24454** |
| Gold common-origin clustering (privileged label) | 0.25293 |

Neural minus statistical utility on a post-hoc paired sample: **+0.00526**, conditional 95% interval **[−0.00133,+0.01334]**. It crosses zero; **no clear superiority over the statistical method**. Neural minus ungrouped reporters: **+0.06237 [0.01841,0.10945]** (conditional on chosen seeds and generator).

For short histories, the neural detector recovered more complete groups than the error-correlation rule; with shared misinformation it did worse. No method perfectly knows hidden source structure in the difficult settings. E124 frozen's threshold calibration is from different synthetic data, so even gold grouping does not guarantee optimal utility under distribution shift.

## Audit and artifacts

See `TASK.md`, `RESEARCH_REPORT.md`, `results/summary.json`, `results/aggregate.json`, `results/posthoc_controls.json`, `TRAIN.log`, `CONTROLS.log`, `TEST.log`, and `CLEAN_VERIFY.log`. `results/seed_130{1,2,3}_copy.pt` are actual trained binary checkpoints. The full ZIP also includes unchanged E124 and earlier parent checkpoints.

The source includes no real-world reporter histories or autonomous evidence collection. All model training and tests occur locally on CPU. GitHub Actions/full repository CI are not verified. **Draft research only: DO NOT MERGE / DO NOT PROMOTE.**