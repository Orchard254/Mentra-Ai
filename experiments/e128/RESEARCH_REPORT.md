# E128 — Intervention changes the evidence, but neural generalization fails

## Executive result

**E128 demonstrates that a learned neural pair scorer can use randomized interventions to infer directed relationships in one engineered synthetic environment. The experiment FAILS the critical out-of-generator stress test.** The underlying obstacle in E127—confusing copying with shared causes—is partly addressed by isolated randomized probes, but the neural score is extremely sensitive to changing probe frequency and still attributes effects to copying if the injected information leaks through another channel.

## Methods and provenance

Three genuinely trained CPU PyTorch heads, **1,844 new parameters each**, for research-lineage seeds 1301/1302/1303. Saved E124 TrustNet, E125 CopyNet, E126 DependenceNet, E127 TemporalDependence, and earlier E106–E123 heads are **loaded read-only**, fingerprinted, and never updated. The original E105 official student is missing and is not the object trained here.

`e128_intervention.py` creates event-level randomized canary assignments (one reporter may be injected with a binary answer that is independent of the true value), with previously verified historical truth as another observable. True parents, copy lags and contamination identity **are withheld from all model features, optimization targets and dev checkpoint selection**; they are supplied only to the separate scorer after inference. Training target: actually observed **later reports** by the target reporter, not edge labels. Features include engineered coincidence/correlation at lags 0,1,2 and source reliability drift; the decoder is a programmer-supplied no-copy/lag0/lag1/lag2 probability mixture. Model chooses graph edges at a fixed q_copy >=0.50. Architecturally assisted source comparison is not self-discovered causal reasoning.

Primary simulator assumption: five reporters, full historical record of 240 facts, ~90% randomized probe opportunities, one-hop forest of roots and copying children. Baseline uses chance level of a random canary bit under no-copy and Bonferroni-corrected exact binomial tail. Under a physically isolated randomized intervention, high repeated copying-specific response supports a causal **effect of the probe** on the other reporter; it does not prove the transmission path is directly reporter-to-reporter if a hidden shared broadcaster can also convey the probe.

## Preserved complete-network scores: original simulator

| Regime; 375 networks each | E128 | Fixed exact randomization |
|---|---:|---:|
| Immediate copy | 340 | **365** |
| Delayed copy | **343** | 285 |
| Reliability shift | **336** | 291 |
| Shared misinformation | **331** | 249 |
| Combined | **252** | 131 |
| All reporters independent | 354 | **366** |
| Probe leaking through unobserved common channel | 334 | **346** |

The saved model accurately recovers most true lags for confidently detected true links. But fixed `.50` graph link threshold already yields **29 false links in 375 no-copy primary networks**, while the exact randomization baseline creates 9. Scrambling observed canary bit labels produces a sharp drop in correct detected true links, so evidence of intervention use exists even though final calibrated precision is imperfect.

## First important negative: separate generator, after initial outcome inspected

The second generator **does not call the primary generator**. It independently builds a Markov truth stream, per-source random-walk reliability, longer common shocks, lower and unbalanced intervention frequency (~45% of events), 74–95% copying fidelity, and possibly transitive copy chains. The separate code was authored by the same investigator *after seeing E128’s original results* and is therefore a **post-hoc stress test, not an independent external exam**.

| 270 previously unseen networks/condition | Frozen E128 | Fixed exact randomization |
|---|---:|---:|
| Sparse probes | **59** | 24 |
| Mixed lags | **52** | 21 |
| Smooth drift | **51** | 15 |
| Long misinformation bursts | **67** | 20 |
| Two-hop source chains | **44** | 20 |
| **No copying whatsoever** | **44** | **270** |
| Shared broadcast contamination | **20** | **263** |

**Most critical error:** E128 creates **633 false copying edges across the 270 sparse no-copy cases** and fails 226/270 complete graphs, whereas exact Bonferroni testing creates zero false edges. On leaked canaries it creates **820 false links**, while the test creates far fewer. These numbers falsify any claim of reliably learned causal copying identification. For copy-heavy changed conditions, E128 is more *sensitive* than exact hypothesis testing, but the extra links frequently include false positives; strict full-graph accuracy remains low.

The poor results likely reflect (hypothesis, not demonstrated proof) **lack of probe-count calibration, engineered source-correlation features, and a fixed decision threshold**. The training simulator exposes about twice as many interventions per historical span as the challenge simulator. Strong learned confidence does not automatically account for the reduced evidence. A direct causal-edge claim is impossible when a third channel leaks the intervention.

## Second post-training confirmation

A new RNG from the original *same simulator family* supports the distribution distinction, not generalizability. On 270 fresh original-simulator cases/condition across three seeds: immediate **247/270**, delay **244/270**, drift **251/270**, shocks **242/270**, combined **180/270**, no-copy **262/270**, leaked probes **235/270**. Those results remain broadly close to the original primary scores. The pre-existing exact randomization comparator continues to be more conservative on no-copy and leaked probes. A Bayesian four-choice comparator using fixed assumed 0.78 copying-match chance and a 0.10 directed-edge prior was added after the first results and is expressly labeled a **post-hoc**, intermittently weaker comparator.

## Why the result is still scientifically informative

1. **Observations are insufficient in E127:** correlated reporters may be copying or responding to a shared false event.
2. **An isolated random intervention supplies directional evidence:** canary-matching and its lag are informative, and E128 truly used that information (canary-shuffle ablation).
3. **The structure is not reliable out of distribution:** lower intervention frequency causes unjustified neural edges; simple randomization testing correctly abstains when data are weak.
4. **Intervention exclusion matters:** canary received via a hidden broadcast path does not identify direct source-to-source copying.
5. **Success in one simulation cannot qualify a continually learning model:** earlier parents remained frozen, but this study does not validate unsupervised causal learning or solve catastrophic forgetting on the actual Academy student.

## Reproducibility and files

The full ZIP contains all authentic checkpoint files and sources from the predecessor E127 archive, plus E128 trained weights for three seeds, training/dev/test generator, separate challenge generator, saved statistical tests, full score JSON, per-network failure examples, CLI and focused regression tests. `parent_checkpoint_hashes.json` includes the SHA256 of all E124–E128 checkpoint binaries before the reproducibility rerun. Seed1301 full 300-update retraining reproduced the exact E128 checkpoint **bytes**, and 15 previous/new checkpoint SHA256 snapshots stayed unchanged. Combined E119–E128 regression checks: **126 passed**. The archive independently verifies SHA256 for every included entry and tests from a clean extraction.

No hosted CI verified; owner previously reported GitHub Actions credits exhausted. No files merged to `main`. This remains research on E106-derived surrogate checkpoints because the original E105 accepted student is unavailable.

## E129 falsification target

Do **NOT** increase accuracy merely by tuning E128’s threshold on the failed test set. Instead, explicitly calibrate evidence quantity and null false-attribution rates using *development-only* intervention budgets and abstention, and prospectively freeze thresholds before a third simulator authored independently of those tuning choices. Compare with exact randomization and Bayesian change-point models. A strong next result would retain direction/lag recall **without** inventing links under sparse no-copy reports or leaked probes.