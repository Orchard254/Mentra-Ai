# Mentra V52: independent bridge corroboration on the V51 development grammar

**Status:** Development-only safety experiment. **Not** a pretrained-transfer, neural concept-learning, continual-learning, or real-world noisy-oracle breakthrough. Historical V46 environment mismatch and GitHub CI blocker remain unresolved.

## Research question

The V51 single-feedback-bit corruption audit rejected only 56 of 192 injected errors. A clean parity union-find can accept an incorrect edge connecting previously disconnected components without detecting a contradiction. Can we identify *which* verifier claims lack an alternative graph path, obtain extra, separately counted verifier evidence for them, and fail closed under a precisely limited one-error model?

## Design and threat model

V52 inspects only the topology of 256 named action records and 64 initial same/different verifier records per existing development seed and codebook. Each of the four factor-channel graphs includes observed action edges (their parity comes from the known named action) and observed verifier edges. For each verifier edge, its two endpoints are connected using *all other observed edges* with that verifier query excluded. This is calculated without inspecting its answer bit or any teacher factor-state labels.

- **Cycle-supported query:** Its endpoints remain connected without the query. If the complete signed graph is contradictory, **refuse the whole model**, rather than guessing which answer is wrong.
- **Uncorroborated bridge query:** Its endpoints are disconnected without it. Obtain **two additional paid replies** to that same `(left, right, channel)` question, each through a separate oracle request. If the two disagree, **refuse**. If they match, their majority replaces the initial answer if necessary; continue with original V51 discovery and verify all graph constraints.
- **Missing, malformed or fabricated confirmation evidence:** Refuse. The learner never obtains hidden test states, unlabeled truth labels, codebook mapping, or the synthetic oracle internals. The **evaluation simulator** independently reconstructs permitted *training* observations and calls the deterministic training-data teacher for each new paid query.

**Assumption essential to the result:** In each three-answer set, at most one reply is corrupted. This is **not** defense against two colluding, correlated, or identically miscalibrated answers. The deterministic synthetic teacher does not prove that two requests are statistically independent in a real setting. There is no source-weight or neural model update; learning remains a symbolic hypothesis-class procedure.

## Exact development results

Existing nonsealed V46 seeds `64701`, `64702`, `64703`, each run with two token-ID codebooks `A` and `B`. Codebooks are two recodings of the same seed, **not six independent replications**. Every run uses 256 action triplets, 64 initial verifier answers, and an additional two paid confirmations for every structurally uncorroborated bridge. The downstream GF(2) solver retains eight current-task labels per each of six tasks. Test outcomes use heldout permutations and original rule targets solely for evaluation.

| Development seed | Codebooks | Bridges per codebook | Cycle-supported per codebook | Additional paid verifier answers per codebook | Correct / answered new predictions across both codebooks |
|---|---|---:|---:|---:|---:|
| 64701 | A, B | 64 | 0 | 128 | 1,280 / 1,280 |
| 64702 | A, B | 58 | 6 | 116 | 1,280 / 1,280 |
| 64703 | A, B | 64 | 0 | 128 | 1,280 / 1,280 |
| **All six calibrations** | 2 per seed | **372** | **12** | **744** | **3,840 / 3,840** |

Complete six-task chains: **6/6 codebook calibrations**. An injected one-bit corruption at every one of the 384 original verifier-answer positions, treated as **384 separate counterfactual trials**, yields **372 corrected bridge errors**, **12 refused cycle contradictions**, and **0 silently wrong accepted predictions**. This is an attack-model result, not new independent training data. Confirmation queries are charged for each run; the counterfactual trials are not aggregated as additional physical label requests.

**Full cost for six clean calibrations:** 1,536 sampled action triplets, 384 initial verifier answers, **744 additional verifier answers**, therefore **1,128 total verifier bits**, plus up to 288 downstream current-task labels. This is **2.94× the previous verifier query cost**, excluding the cost of symbolic graph construction, repeated oracle latency, and future inference. The cost does not demonstrate that prior learning makes future learning cheaper.

## Negative controls and injected failures

Sixteen additional unit tests cover topology-versus-label separation, exact query accounting, missing/extra repeats, conflicting repeats, malformed types, cycle corruption, protected-seed refusal, and rejection of actions that are **not** a single involutive token swap (e.g. a three-token rotation or two simultaneous swaps). A deliberate *two-correlated-false-confirmation* control still finds cases accepted by the algorithm: this violates its threat model and must not be hidden.

**Unsupported mechanisms are rejected, not learned.** This is a verifier-integrity improvement for V51's fixed twelve-token/four-disjoint-pair/ordered-key grammar, not a solution for unknown causal mechanisms. Named action IDs remain supplied. The symbolic parser uses no trainable neural parameters and the source Transformer remains frozen; retention is by nonmodification, not shared plasticity.

## Reproduction

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_v52_feedback_integrity_dev \
  --seeds 64701 64702 64703 --namespaces A B \
  --output docs/research/V52_BRIDGE_CONFIRMATION_DEV_2026-11-11.json
```

On Python 3.13.5 / PyTorch 2.10.0+cpu, the combined V46–V52 dependency-subset suite: **181 tests passed, 0 skipped**; V52's focused suite: **16 passed**. No external download or protected evaluation was used. This is not a successful full GitHub CI run and does not replicate historical V46 Python 3.12.14/PyTorch 2.15.0+cpu results.

## Next falsifiable research questions

1. Reduce the expensive two-repeat bridge policy by *actively selecting new **distinct** graph edges* that close cycles, then measure what genuinely independent cross-checks buy compared to repeating the identical query. Never silently label an unsupported bridge.
2. Challenge the grammar itself with non-involutive and multi-token causal edits, and assess whether a learned mechanism can represent them rather than merely refusing them.
3. Keep scratch, symbolic, and native-pretrained controls with exact supervision, inference, storage, and compute costs. No protected seeds until a preregistered, independently reproducible protocol is locked.
