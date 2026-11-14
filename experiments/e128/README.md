# Mentra E128 — Randomized canaries and directed source-copying tests

**Final research verdict: A learned neural component uses actual randomized interventions to infer source-to-source relationships in the training simulator, but FAILS to generalize safely to sparser interventions and altered world dynamics. DO NOT MERGE OR PROMOTE.**

## What changed from E127?

E127 could not separate reporter copying from shared misinformation using passive observation. E128 gives a single reporter a random binary canary, independent of an independently verified historical fact, and observes whether other reporters later repeat it. That breaks some observational confounding **only if the canary is isolated**.

Each synthetic network has five anonymous sources and 240 independently verifiable historic events. Reporters may copy one another at lag 0, 1 or 2 with imperfect fidelity, experience reliability shifts, or react to common external misinformation. A second condition deliberately leaks the canary through an unobserved broadcast channel, violating the crucial isolation assumption. All true copying parents, hidden lag labels, and accidental leaks are for **scoring only**.

E128 trains **three newly initialized, 1,844-parameter PyTorch neural heads** using the actual E127 research-lineage checkpoint directory. All previously learned E124–E127 heads and older lineage remain frozen. **No copying-edge teacher labels enter optimizer updates or development selection.** The self-supervised target is a reporter's later historical output; the features include its previously verified past history and the randomly assigned probe recipient and value. The model predicts a four-way probability (independent or copying after lag 0/1/2), with a FIXED `.50` link decision cutoff, selected without seeing the true edge labels. The outer source-pair enumeration, 3 possible lags, copy-expert formula, and decision threshold are **engineered**, not autonomously discovered.

Training: 125 synthetic networks per scenario, seven scenarios = 875 networks/seed, 20 ordered pairs per network, 300 AdamW CPU updates. Dev: 35 per scenario (245 networks/seed), selecting checkpoints **only on held-out report prediction NLL**, not copying accuracy. Three independent model seeds 1301,1302,1303. Parent model checkpoint files unchanged.

## Primary heldout tests: 375 *new networks per condition*

| Condition | E128 neural complete directed graphs | Exact randomized-binomial baseline |
|---|---:|---:|
| Immediate copying | 340/375 | **365/375** |
| Copy delays 1–2 events | **343/375** | 285/375 |
| Shifting source reliability | **336/375** | 291/375 |
| Shared misleading events | **331/375** | 249/375 |
| All difficulties | **252/375** | 131/375 |
| No copying | 354/375 | **366/375** |
| Probe leaked through hidden channel | 334/375 | **346/375** |

Graph score is strict: every directed edge must be correct. One spurious copying edge fails the whole network. The baseline uses *only the observed randomized canary assignments*, a one-sided exact binomial test with a conservative **Bonferroni 0.05/60 family-wise cutoff**, without learned parameters or hidden teacher labels. It is more cautious on no-copy networks.

Scrambling the randomized canary **values**, while leaving the reports fixed, destroys most E128 detections of true copying, demonstrating dependence on the intervention signal. This is a post-hoc information ablation, not a new physical experiment.

## Important failed generalization test: a DIFFERENT generator

Written *after inspecting the initial positive results*: an independently coded **but same-author, post-hoc** challenge generator has sparser interventions (~45% versus ~90% of events), gradually drifting reliability, longer misinformation bursts, possible transitive edges, and shared-channel canary contamination. No model weights, thresholds, or original primary datasets were changed in response.

| New test (270 graphs/condition) | Frozen E128 | Exact randomization test |
|---|---:|---:|
| Sparse interventions | **59/270** | 24/270 |
| Mixed delays | **52/270** | 21/270 |
| Smooth reliability drift | **51/270** | 15/270 |
| Longer common misinformation | **67/270** | 20/270 |
| Two-hop true copying graph | **44/270** | 20/270 |
| **No copying at all** | **44/270** | **270/270** |
| **Unobserved broadcast contamination** | **20/270** | **263/270** |

This is **an unacceptable false-positive failure**: on 270 entirely no-copy sparse-probe networks, E128 alleged 633 false directed copying edges. The conservative exact randomization test alleged zero. High primary in-simulator accuracy therefore does NOT demonstrate reliable causal source identification.

A second, newer RNG confirmation within the *original* generator showed E128 still performs relatively well there. This confirms the **distribution shift** rather than rescuing the result. The separate generator is not a sealed real-world benchmark.

## Classical comparisons

- **Exact randomized-binomial familywise test**: conservative, a stronger option when falsely accusing independent reporters matters. Controls probe assignment and observed source output rather than historical copying labels.
- **Post-hoc parametric Bayes factor** (`e128_controls.py`): assumes a 0.78 match rate when copying, a 10% prior on each directed copying relation, and independent source reports otherwise. It was added after observing initial neural results and performs inconsistently. Never present it as a preregistered comparator or an established neural advantage.
- **No links**: trivial 100% accuracy in no-copy networks, zero recall when a true copy exists; discloses class imbalance and the high cost of false allegations.

## Reproduction

Extract the **full ZIP** to a directory so `mentra_e106/` through `mentra_e128/` are sibling directories, then run from its root:

```bash
python -m pytest -q mentra_e128/test_e128_intervention.py
python -m pytest -q mentra_e119/test_e119_relations.py mentra_e120/test_e120_learned_join.py mentra_e121/test_e121_multihop.py mentra_e122/test_e122_unknown_stop.py mentra_e123/test_e123_evidence.py mentra_e124/test_e124_trust.py mentra_e125/test_e125_hidden_copies.py mentra_e126/test_e126_unsupervised.py mentra_e127/test_e127_temporal.py mentra_e128/test_e128_intervention.py
python mentra_e128/e128_predict.py --seed 1301 --mode delayed --episode 17 --audit
python mentra_e128/e128_predict.py --seed 1301 --generator challenge --mode no_copy --episode 17 --audit
python mentra_e128/e128_intervention.py --seed 1301 --steps 300 --ntrain 125 --ndev 35 --ntest 125
```

The saved binary checkpoint files are `mentra_e128/results/seed_1301_intervention.pt` etc. `results/summary.json` holds exact pooled counts for both generator families; `results/challenge_*.json` preserves failure examples and full edge precision/recall counts. `RESEARCH_REPORT.md` records limitations. The saved models are actual PyTorch optimizer-trained models; no predictions are hard-coded by target identity.

**Lineage boundary:** the actual original E105 accepted Academy student is unavailable. This is a continuously archived **E106 surrogate research lineage**, not the official Mentra learner. The original prior weights are frozen and unchanged, but that does **not** establish solved catastrophic forgetting. No real-world copying claims can be made from this synthetic experiment.