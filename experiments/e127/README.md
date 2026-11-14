# Mentra E127 — Delayed copying, reliability drift, and shared common shocks

**Research verdict:** E126 fails catastrophically outside its original source-report simulator. E127 learns a new label-free temporal dependency detector that does better than frozen E126 on several changed regimes, but a simple lag-aware statistical method beats it in every condition on a separate post-training confirmation. Hidden common causes remain unresolved. **DRAFT; not eligible for merge or official Academy promotion.**

## Exact experiment

This experiment reads original saved E126 `DependenceNet` weights, E125 supervised `CopyNet`, and E124 `TrustNet`, without modifying any. E127 adds **1,756 trainable parameters** per lineage for seeds 1301, 1302, 1303. The earlier E119–E126 and other E106-surrogate checkpoints remain untouched.

The independently implemented `e127_world.py` generates **five-reporter** networks with 80 previously verified historical binary facts and one current fact. Reporters can copy a parent's report from 0, 1, or 2 historical events earlier; copy fidelity may be only 75–96%; independent reporter quality can drift; and a shared misleading external event can cause **unrelated** reporters to make the same error. One special regime contains **no copying at all**, but strong external misdirection.

The generator is independent source *code* from E125/E126, but it was authored within this same study. **It is not an externally validated real-world or independent research-team test.** The temporal mechanisms were chosen after E126's earlier performance was known. E127's model, classical comparator and tests are evaluated on the **same E127 generator family** used to train the new model. A second RNG test was generated after model weights and controls were fixed, but is not external.

E127 training uses **only prior observed reports and independently verified prior answers**. No source-group/copying labels, hidden copy direction/lag, latent source quality or currently unknown answer enter training features, loss, checkpoint selection, inference, or group thresholds. It predicts 32 withheld prior reports conditioned on first 48 prior reports. A programmer supplies a four-way likelihood mixture: independent reporting plus copied from 0, 1 or 2 events earlier, alongside engineered time-alignment, error-correlation and crowd-shock features. Inference uses a fixed `q_copy >= 0.50` and **programmed union-find**; neither the mixture structure nor clustering mechanism is autonomously discovered.

## Primary test (three seeds, 180 different networks per seed and mode)

| Held-out source regime | Frozen E126 complete groups / 540 | Trained E127 / 540 | Fixed lag-statistical / 540 |
|---|---:|---:|---:|
| Immediate copying | 487 | 355 | **518** |
| Delayed 1–2 events | 49 | 352 | **484** |
| Changing source reliability | 113 | 442 | **530** |
| Shared misleading events | 8 | 128 | **252** |
| All difficulties | 28 | 275 | **436** |
| No copying but shared misinformation | 5 | 274 | **326** |

The **no-copy** oracle is 540/540 by leaving all five reporters independent. E127 incorrectly connects independent sources in about half such cases, often worse than simply abstaining from claims about copying. A fixed non-neural lag-aware Bayes-factor test with global-shock exclusion beats E127 on these test sets, but is still far from solving common causes.

## Fresh after-training confirmation (three seeds, 140 new networks per seed and mode)

| Source regime | E127 / 420 | Non-neural lag / 420 |
|---|---:|---:|
| Immediate copying | 276 | **384** |
| Delayed copying | 280 | **377** |
| Changing reliability | 344 | **403** |
| Shared misleading events | 81 | **188** |
| Combined changes | 213 | **335** |
| No-copy / misinformation | 203 | **251** |

A more conservative E127 cutoff `q >= 0.7` is analyzed only as a **post-hoc trade-off** (not the primary evaluation). It can help, but no single cutoff learned solely from source-observation likelihood makes the false-attribution problem go away.

## Final answer quality

`e127_downstream.py` passes inferred reporter partitions into the **unchanged** saved E124 TrustNet. Each method chooses its answer/abstain threshold on *separate, verified development current answers*, never on test labels or hidden copy groups. Utility is +1 correct confident answer, −3 confident error, +0.1 abstention. Results vary by regime and seed; in delayed and combined difficulties, **treating all reporters independently outperformed the neural grouping on average**. Even privileged oracle provenance grouping does not always yield the highest utility, because E124 is miscalibrated under drift.

## Reproduce

The full ZIP root contains all retained E106–E126 research modules with actual checkpoints and `mentra_e127/` with new checkpoints, source, results and original scores:

```bash
python -m pytest -q mentra_e127/test_e127_temporal.py
python mentra_e127/e127_predict.py --seed 1301 --mode delayed --episode 17
python mentra_e127/e127_predict.py --seed 1301 --mode combined --episode 17 --audit
```

`--audit` reveals synthetic true copying parents and groups **only after** inference. Do not use it to drive training. `python mentra_e127/e127_temporal.py` retrains all three new models deterministically and re-evaluates the original primary test. `python mentra_e127/e127_confirmation.py` evaluates an additional fixed-seed post-training set, and `python mentra_e127/e127_controls.py` runs the nonneural competitor and cutoff-sensitivity audit.

A clean-extracted archive was checked by SHA-256; the combined E119–E127 focused regression suite passed **111/111 tests**. Seed 1301 retraining was **byte-for-byte identical** to its saved checkpoint. Hosted GitHub Actions are not available/verified because the owner's Actions credits were reported exhausted.

**Scientific boundary:** An observational model cannot generally distinguish direct copying from a common source of misinformation with only correlated binary reports. Identifying *causal copying* requires interventions or independent information about timestamps, communication paths and shared exposures. The original E105 accepted model remains unavailable; this E106-surrogate series is not the officially qualified continual-learning student. Previous weights were frozen and unchanged, but this does **not** prove catastrophic forgetting has been solved generally.