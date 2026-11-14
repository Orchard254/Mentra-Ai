# E130 — Feedback-updated neural decisions: standalone feasibility pilot

**Status:** exploratory, not preregistered, NOT qualified; do not merge/promote into Mentra Academy.

## What this test is and is not

This pilot was run after E129 using a fresh, self-contained synthetic source-report generator, not the authentic saved E129 checkpoint. The prior binary archive was unavailable, so **this is not an E129 lineage continuation**. It does not change `main`, frozen research weights, or the accepted F1 student. No real-world relationship inference is claimed.

Question: does updating a small neural decision head using *verified outcomes from its own assertions plus a random audit of abstentions* increase useful detection of actual directed-copy links under a distribution shift, compared with static neural weights and matched classical controls?

The feedback mechanism: each network has five reporters and 20 possible directed-copy claims. Before a new network's hidden parent labels are visible, the neural head produces evidence scores. An independent verifier subsequently reveals truth for 30% randomly audited candidate links and all links receiving pre-feedback confidence >=0.90. Both the neural and logistic models then update on **exactly the same revealed examples**. Other links remain unverified. Feedback is supervised learning; it is not autonomous self-discovery or reinforcement learning on an external system.

## Test design

- Three independent seeds: 1301, 1302, 1303.
- Per seed: 168 warmup networks, 168 feedback networks, 126 development networks, 144 shifted evaluation networks.
- Aggregate test: **432 distinct generated networks**, 8,640 possible directed pairs; **552 genuine direct edges** and 8,088 non-edges. Eight modes include ordinary, sparse, drift, common shocks, two-hop, no-copy, hidden broadcast leaks, and near-unobservable.
- Inference features use recorded randomized source-specific bits, other reporters' observed responses, and previously verified event truth. The target source-to-source parent edge is not an inference feature.
- Neural gate is a 22→24→12→1 PyTorch network, trained with genuine Adam weight updates; logistic comparator uses an SGD log-loss classifier. Both see the same audited feedback cases. Baselines are pre-feedback snapshots and an exact conservative Bonferroni binomial canary test.
- Decision thresholds for both learned models selected only using development labels under false-positive constraints. Evaluation shifted test labels are used only for scoring.
- Shuffled-label feedback ablation sees the same selected input cases and number of updates but randomised feedback truth labels; this is a negative control.
- A single local generator implements both learning and shifted evaluation modes. The shift modifies event persistence, source reliability, probe density and corruption; **the shifted test is not independently coded or externally blind**. Analysis is exploratory and selection/tuning of protocol was not sealed before the pilot.
- `--quick` reproduces this exact stored pilot. The script also offers a more expensive run without `--quick`, which was not completed. Do not treat incomplete runs as additional evidence.

## Heldout results

| Method | True links claimed / 552 | False links claimed / 8,088 | Recall | Precision | Per-pair utility |
|---|---:|---:|---:|---:|---:|
| Neural before feedback | 180 | 69 | 32.61% | 72.29% | 0.0940 |
| **Neural after verified feedback** | **230** | **62** | **41.67%** | **78.77%** | **0.1017** |
| Neural after *shuffled* feedback | 107 | 36 | 19.38% | 74.83% | 0.0982 |
| Logistic before feedback | 298 | 70 | 53.99% | 80.98% | 0.1059 |
| **Logistic after verified feedback** | **285** | **56** | **51.63%** | **83.58%** | **0.1096** |
| Exact randomized binomial test | 69 | 3 | 12.50% | 95.83% | 0.1061 |

Utility = +1 for a true link correctly asserted, −3 for false link asserted, +0.1 for abstention on any pair. This utility formula was selected for continuity with E129 and does not measure real-world consequences. Thresholds are independently set on dev per model; the post-feedback neural improvement does not come from using the test set for threshold adjustment.

## Interpretation

The neural head detected 50 more genuine links and 7 fewer false links after verified feedback than its own frozen snapshot. Scrambled feedback performed worse on recall, supporting (within this simulator) the importance of correct outcome labels rather than just doing more optimizer steps.

However, online logistic regression made more correct detections and fewer errors than the updated neural model. The exact binomial rule made very few false assertions but abstained on most genuine links. **No proof of neural superiority; no breakthrough on catastrophic forgetting.** Even though a past neural checkpoint snapshot is preserved, we are not updating the authentic E129 network nor testing retention across accepted Mentra skills.

## Artifacts, verification and limits

- `e130_feedback.py` — standalone runnable synthetic world, feature extraction, feedback training, tests and baselines.
- `test_e130_feedback.py` — six focused tests: deterministic generation, hidden labels absent from features, no-edge regimes, split determinism, dev decision safety, nonzero neural gradients.
- `results_quick.json` — exact per-seed stored metrics and weight fingerprints.
- `test_results.txt` — local test transcript (6 passed after correcting an overly strict test assertion; code itself unaffected).
- `SHA256SUMS.txt` — byte integrity manifest of the above files.
- CPU Python, PyTorch 2.10, SciPy and scikit-learn; zero hosted CI verification.

The central unanswered question remains: can actual E129 checkpoint weights be updated by feedback without destroying earlier skills, and can an independently authored stress test validate gains over logistic and exact statistics? **Do not merge/promote this pilot.**
