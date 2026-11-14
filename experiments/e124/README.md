# Mentra E124 — Learning to discount copied sources using verified history

Research-only next-stage experiment after E123. In E123, a learned evidence-based stopping policy frequently gave too much weight to two agreeing reports copied from one origin. E124 tests a **separate trained trust model** on an evidence-generation task with explicit synthetic provenance metadata and previously verified source histories.

**Important:** This is a frozen-component **E106 surrogate research lineage**, NOT an official Mentra Academy student, and not a solved-catastrophic-forgetting claim. The new model does not discover source provenance; origins are supplied by synthetic grouping metadata. Source history is a set of verified *earlier* outcomes, not the hidden answer to the current question.

## Run after extracting the ZIP

Requires Python 3.13, PyTorch 2.10, NumPy, pytest, scikit-learn (indirect earlier modules). CPU only. The complete ancestor source and actual checkpoints are included.

```bash
cd mentra_e124
python e124_predict.py --seed 1301 --mode positive_copy --changed-history
python EVALUATE_E124.py
python E124_CONTROLS.py
python E124_PAIRED_CI.py
cd ..
python -m pytest -q mentra_e119/test_e119_relations.py mentra_e120/test_e120_learned_join.py mentra_e121/test_e121_multihop.py mentra_e122/test_e122_unknown_stop.py mentra_e123/test_e123_evidence.py mentra_e124/test_e124_trust.py
```

The prediction demo prints new reports and prior verified success counts, then E124's saved neural decision, and only afterward a diagnostic current truth (never fed to the model). To reproduce the exact first saved head use `python e124_trust.py --seed 1301 --steps 500` (will overwrite the checkpoint with an identical saved tensor state).

## Main result, 3 saved seeds, independently new sampled synthetic cases

Decision utility is defined in `TASK.md`; **each method has its own DEV-chosen threshold**. Counts below aggregate three model seeds and separate synthetic episodes.

| Holdout set | Samples | E124 utility | Raw copied votes | Deduplicated majority | Reliability-weighted statistical baseline |
|---|---:|---:|---:|---:|---:|
| Standard new sources | 9,600 | **0.3508** | 0.0836 | 0.1818 | **0.3517** |
| Heavy copying | 6,600 | **0.5530** | −0.6349 | 0.2848 | 0.5240 |
| Five independent origins, unseen group count | 6,000 | **0.3888** | 0.0861 | 0.2157 | 0.3872 |
| Short source history, only 3–7 verified examples | 6,600 | **0.2556** | 0.0640 | 0.1466 | 0.2244 |

**Primary negative:** The learned method and classical reliability-aware model **TIE** on ordinary evidence. The learned model has modest advantages on copied sources and short histories *in this generated distribution*, but one should not assume this transfers to real-world sources. The privileged reference using latent reliabilities (information unavailable to real inference) is stronger.

**Paired conditional bootstrap** for learned minus reliability-weighted utility: ordinary −0.00089 [−0.01113, +0.00964]; copied +0.02908 [+0.01759, +0.04040]; new 5-origin count +0.00158 [−0.01147, +0.01453]; short history +0.03124 [+0.01335, +0.04985]. Bootstrap treats synthetic episodes as independent and conditions on 3 chosen models; it does not quantify full research uncertainty. Written after inspection; not independently sealed.

### Paired interventions (post hoc)

On 3,000 **additional** synthetic cases with one moderately reliable origin copied 5–9 times, a false observation that it was *two independent sources* increased learned confidence in its claim. Restoring accurate common-origin metadata reduced that confidence in the expected direction in **92.2–94.7%** of cases across three seeds. When the copied source happened to be wrong, its mean apparent support dropped from approximately **0.40–0.43** to **0.30–0.33**. This uses **programmed grouping**, not unsupervised clone discovery.

On another 900 cases, altering a source's previously verified success rate to 95% (but not its current claim) changed E124's predicted probability by an average of 0.23 points; 670/900 changed by more than 0.10. This is an **artificial counterfactual**, not an actual long-term online update.

### Replay through frozen graph skills

The **real saved E121 neural edge scorer** routed **960/960** additional graph cases to their generated endpoints without using the true path length. Then E124 independently assessed fresh local source reports: **433 correct answers, 45 wrong confident answers, 482 abstentions**. Traversal and endpoint classification are furnished by a **hand-coded scaffold**; it is inaccurate to call this a completely learned agent that independently chooses when to stop.

All old E119/E121/E123 saved fingerprints and file hashes were verified before/after. E124 changed only its own new head weights. See `RESEARCH_REPORT.md` and JSON reports for raw counts and negative controls.

## Packaging

`E124_SHA256_MANIFEST.json` checks all archived inherited files and newly generated evidence; source results/summary is on GitHub, exact binary checkpoints remain in the owner-visible ZIP. No merge into `main`, no official Academy promotion; host GitHub Actions have not been verified.