# Mentra E131 — Retention-Aware Neural Plasticity on Genuine E129 Checkpoints

**Date:** 2026-11-14. **Verdict:** **FAIL preregistered acceptance; keep research DRAFT; DO NOT MERGE.**

## Provenance and experiment decision

E131 starts from each exact saved E129 `EvidenceGate` neural model (1301–1303), loaded from the owner-supplied authentic E129 / E130 research archive. The original E129 checkpoint bytes and frozen ancestor models remain unchanged. This **is the E106-surrogate research lineage**, not the Academy accepted F1 student. The E131 protocol was committed to GitHub branch `experiment/e131-retention-aware-plasticity` at **`ddac82e91368b87834d9bb6ed29580d8920d6b53` before E131 training**.

E130 established that ordinary feedback updating sometimes degraded old-family behavior. E131 tested, without post-hoc tuning, four responses to the same update problem: ordinary fine-tuning, 20%-memory replay, fixed-strength diagonal-Fisher anchoring, and last-layer-only selective updates. The comparison also includes frozen E129 and its frozen logistic regression comparator. This is supervised learning from oracle-verified simulated copying links, **not** independent causal discovery, external real-world source attribution, or verified continual learning of the official Academy model.

### Main result: all three genuine E129 seeds, pooled

**Shifted synthetic challenge** — **504** new-RNG networks, 10,080 possible directed links, **803 real links**. Methods use the same source cases and thresholds chosen on DEV only.

| Arm | True links detected | False links asserted | Exact network graphs | Utility (+1/-3/+0.1) | Paired change vs E129, 95% conditional CI |
|---|---:|---:|---:|---:|---|
| Frozen E129 | 637 | 20 | 363 | **0.1507242** | reference |
| Ordinary full fine-tuning | 674 | 22 | 379 | 0.1534127 | +0.0026885 [+0.0007535,+0.0047321] |
| **20% replay** | **668** | **23** | **380** | **0.1525694** | +0.0018452 [+0.0002676,+0.0032143] |
| Fisher protection (lambda 20) | 675 | 22 | 380 | **0.1535020** | +0.0027778 [+0.0007537,+0.0048710] |
| Selective final-layer-only | 637 | 20 | 363 | 0.1507242 | +0.0000000 [0,0] |
| Frozen original logistic | 683 | 35 | 384 | 0.1502183 | −0.0005060 [−0.0038500,+0.0023614] |

**Old-family regression** — **576** fresh E129-world networks, 11,520 potential directed links, **826 real links**.

| Arm | True links detected | False links asserted | Exact graphs | Utility |
|---|---:|---:|---:|---:|
| Frozen E129 | 663 | **31** | 436 | **0.1434549** |
| Ordinary full fine-tuning | 697 | 64 | 430 | 0.1372309 |
| **20% replay** | **687** | **37** | **443** | **0.1437153** |
| Fisher protection | 697 | 65 | 430 | 0.1369618 |
| Selective final-layer-only | 663 | 32 | 435 | 0.1431858 |
| Frozen logistic control | 754 | 89 | 460 | 0.1349566 |

### Interpretation

- **Replay offers the best stability/plasticity compromise in this experiment**, retaining the E129-family utility (difference **+0.0002604**) while improving shifted-family utility (difference **+0.0018452**). But replay **increases old-family false copying assertions by six** (31 → 37). That directly violates the preregistered no-extra-old-errors criterion; E131 is NOT qualified.
- Ordinary full updates and diagonal-Fisher (precommitted lambda=20) showed stronger shifted-family gains but **worse earlier-family behavior**: 31 → 64/65 wrong copying claims and utility drops ≈0.0062/0.0065. Fisher diagonal penalties at this chosen strength did not protect well. A different strength would be a new study; do not silently retune this result.
- Last-layer-only updates changed 17 parameters but shifted-family outcomes matched the frozen model; there was no useful improvement, and old-family FP increased by one due to DEV threshold calibration.
- No-copy challenge networks generated zero false links for every method, but **broadcast-contamination** challenge cases still produced claims (static 2, replay 2, full/Fisher 3). New-RNG results from old simulator families cannot prove copying or broad causal inference.
- The paired bootstrap is **conditional on three saved seeds and these known synthetic generators**, not an external blind significance test. Threshold selection is DEV-only, but different model-calibrated decision thresholds influence error counts. The unchanged inherited threshold is also scored in per-seed results for comparison.
- **No arm passes all preregistered qualification gates**. These results are not proof that catastrophic forgetting has been solved. The Academy F1 accepted student was not loaded or retested.

## Design and training

- E129's real 1,793-parameter neural gate is cloned identically for every neural arm. Original E128/E129 weights are frozen/read-only. Verified original E129 SHA-256 and model fingerprints are rechecked after training.
- 7 E128 challenge modes, per seed: **24 TRAIN + 12 DEV + 24 shifted TEST** new-RNG networks per mode. Eight E129-old-family modes, per seed: **14 separate training-memory + 24 old-family regression networks** per mode. Existing previously seen simulator families, so neither evaluation is externally sealed.
- **Fixed current-task audit budget across arms**: assert using *frozen* E129 at its original fixed threshold, then audit those assertions plus a random 30% of other candidate edges. All arms see identical audited current examples; labels arrive only after the frozen policy decides. Between seeds, **3,518 current-pair feedback labels**, 673 positive, were audited. One AdamW optimizer step per training network: **504 steps per arm across the three seeds**.
- Ordinary, Fisher and Selective use the same per-step current feedback. Replay replaces approximately 20% of its audited labels per step with historical-memory examples, without increasing total label count or step budget; its current-task exposure is thus smaller. Fisher uses a diagonal gradient-squared estimate from older **TRAIN-memory only**, multiplied by fixed lambda 20; this is an EWC-like constraint, not guaranteed biological synaptic consolidation. Selective freezes all but the last neural layer (17 of 1,793 parameters).
- Consequence-weighted binary cross entropy; LR 0.0003; AdamW weight decay 0.0001, gradient clip 2.0. Thresholds separately DEV-calibrated using the E129 rule: zero false positives in DEV no-copy/leak networks and ≤0.15% negative-pair claims overall. TEST/retention labels were not used for optimization or threshold selection.

## Integrity / reproducibility

- Original owner-provided E130 archive's **598/598 parent-file digest entries** checked in clean-extraction audit; embedded E129 historical archive's **581/581 SHA-256 entries** checked during training.
- All three newly trained E131 child checkpoints were byte-for-byte reproduced from an independently extracted E130 parent archive, with identical `RESULTS.json`.
  - 1301 `df6071b859ec101d511549f65c60b30dd39bafc761bb156a9b0f1934b16948ef`
  - 1302 `150caf50f22e6225d4f007f4c25f8d3ccbe9680145d903c2cfb2cdaca30626c0`
  - 1303 `56257e1789bf6f7d044ac7fb410374f87277e185a0eb02ac515cebbc71998da9`
- **10/10 focused regression tests passed** locally, and again against clean extraction. This is NOT full-repository CI or externally independent review; GitHub Actions credits have been reported exhausted.
- All source/results/child checkpoints are preserved in the ZIP, along with the full authentic previous E130/E129 lineage as a nested original ZIP. No binary model checkpoints are committed to GitHub.

## Reproduce

1. Extract `mentra_e131_retention_aware.zip`.
2. Extract its `mentra_e130_authentic_feedback.zip` inside a new directory called `parent` beside `e131/`.
3. Install Python dependencies `torch`, `numpy`, `scipy`, `scikit-learn`, `pytest`.
4. Run `python e131/e131_retention.py` then `python -m pytest -q e131/test_e131_retention.py`.
5. Compare three checkpoint SHA-256s and `e131/results/RESULTS.json` with packaged originals. Original ancestors must not be modified.

**Decision:** research-only falsifiable evidence. Keep E131 as an unmerged draft stacked on E130. Replay merits future study under a new precommitted protocol emphasizing *false-claim retention*, not just utility, plus an external simulator or independently collected source evidence. Do not claim accepted student advancement.