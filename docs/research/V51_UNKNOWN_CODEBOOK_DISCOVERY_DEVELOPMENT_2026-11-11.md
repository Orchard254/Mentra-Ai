# Mentra V51 — Unknown-Codebook Relation Discovery (development only)

**Date:** 2026-11-11  
**Repository:** `Orchard254/Mentra-Ai`, draft PR #26; this report is not an independent sealed confirmation.  
**Status:** A successful **symbolic structure-discovery baseline** on the synthetic V50 grammar, **not neural concept discovery**, pretrained forward transfer, or lifelong shared-weight learning.

## Research question and honest scope

Can an observation learner identify which tokens form a physical pair, which context-key position selects it, and which orientation corresponds to a factor **without being given V50's `PAIR_CODES`, `KEY_CODES`, or `orientations()` feature extractor**? We answer **yes for the V50 synthetic generator**, using actual intervention pair differences and named action IDs. The hypothesis class (four disjoint two-token swaps, 12 unique tokens per row, four ordered key roles, binary factors, parity-verifier feedback) is coded by researchers; the learner is a deterministic **symbolic** algorithm. All source/test sentences are from **previously used** V46 development seeds `64701–64703`, not sealed `64801–64805`.

## Protocol and training information

- Generate V46 *existing development* training rows. V46 teacher restricts source training to allowed factor states. This privileged simulator-domain filtering is **not** a discovered learner capability.
- Obtain 256 intervention triplets per seed (one named action ID each, 4 actions balanced). Each triplet includes before, after and restored observations; the restored observation is checked for exact equality to before.
- **Independently** select 64 verifier requests per seed, cycling four factor IDs and drawing two distinct allowed training examples uniformly **before reading their equality answers**. The query policy is **not answer-stratified**. Each answer supplies only one equality bit, not a factor state value.
- Convert to V50 12-token context/payload observations and **randomly relabel all 12 token IDs** with two independently selected deterministic codebooks **A** and **B**. The learner is not shown either relabeling map; that map is only held by the simulator to produce observations and assess heldout data. A/B have the same latent grammar and same seed-specific underlying examples. They do **not** count as six independent data-generating seeds.
- Discover swapped token pairs by requiring each action to interchange exactly two token positions and preserve the token multiset. Infer the four untouched context-key tokens from the action-sensitive set. Infer the semantic factor→key **position** by minimizing inconsistent token-to-pair mappings across named actions, requiring a unique zero-error assignment. Infer key-token→physical-pair mapping from those observations. No fixed physical pair codebook or token IDs are supplied.
- Build four parity constraint graphs from actions plus verifier bits; choose a dominant verified component per factor, then enumerate the remaining three pair-sign gauges. Require a **unique** best sign pattern and exact graph-anchor parity agreement, otherwise **abstain**. All sign choices are made from training feedback, **never from heldout factor labels**.
- Apply discovered parser to V50's withheld key/payload permutations and the existing *engineered GF(2) rule-family* downstream learner. The latter gets **eight current-task labels × six tasks = 48 task labels per seed per codebook**, with test answers used only for scoring.
- The discovered parser has **zero trainable neural parameters, zero SGD steps**, but requires discrete program logic, feature extraction, constraint solving, 256 intervention observations, 64 verifier answers and CPU/memory. Zero SGD is **not** zero compute or a learned training-efficiency gain.

## Canonical outcome: 256 interventions + 64 verifier answers per seed per codebook

| Metric | Codebook A | Codebook B |
|---|---:|---:|
| Full six-task chains | **3/3** | **3/3** |
| Correct / answered / possible new predictions | **1,920 / 1,920 / 1,920** | **1,920 / 1,920 / 1,920** |
| Correct individual factor predictions, up to sign | **128/128 each, all 4 channels ×3 seeds** | **128/128 each, all 4 ×3** |
| Named action triplets across 3 seeds | 768 | 768 |
| One-bit verifier answers across 3 seeds | 192 | 192 |
| Trainable values and optimizer steps | 0 / 0 | 0 / 0 |

The two codebooks are separately calibrated, so total evidence used across six runs is **1,536 action-triplet records +384 verifier answers** plus **48 current-task labels×6 runs =288 task-label requests**. The parser calibrated on A **refuses** every B heldout row for all three seeds until separately calibrated on B. This is evidence-driven adaptation, **not zero-shot knowledge transfer**.

## Exploratory action/verifier budget sweep

| Action triplets / verifier bits per seed | Fully solved A development chains | Outcome |
|---|---:|---|
| 64 / 64 | 0/3 | AMBIGUOUS_KEY_LOCATION |
| 128 / 32 | 1/3 | AMBIGUOUS_KEY_LOCATION; PAIR_POLARITY_UNIDENTIFIABLE |
| 128 / 64 | 2/3 | AMBIGUOUS_KEY_LOCATION |
| 256 / 16 | 3/3 | full recovery |
| 256 / 32 | 2/3 | PAIR_POLARITY_UNIDENTIFIABLE |
| 256 / 64 | 3/3 | full recovery |
| 512 / 512 | 3/3 | full recovery |

The budget sweep was **adaptively explored after inspecting development results**. In particular, **256+16** succeeds across this cohort but **256+32** fails on one seed: with sparse feedback, changes in which connected component is largest can create a new ambiguity. This **nonmonotonic identification behavior** is a real limitation. Do not describe 256+64 as a proven minimum or as a preregistered sample-efficiency result.

## Deliberate bad-feedback audit

We flipped each of the 64 delivered equality bits one-at-a-time, for each of the three development seeds (192 corrupt runs). **56/192 were refused**, while **136/192 corrupted feedback pools were silently accepted**, even though the operational factor predictions on the current heldout rows were unchanged up to sign. This is evidence that error detection is **incomplete**, not that the algorithm is robust to adversarial feedback. A wrong bridge edge can be logically consistent with the observed forest; a contradiction requires redundant evidence. The learner must eventually support uncertainty, validation probes and explicit confidence bounds.

## Baselines and why this is not a learning-to-learn breakthrough

V50's parameter-matched learned key-binding reader reaches 3/3 development chains only after being **given** an engineered orientation extractor. V51 removes that particular oracle but replaces it with a **substantial hand-coded grammar-discovery program**, not a learned Transformer or learned general-purpose parser. The two methods therefore differ in inductive bias and computation and are **not a fair claim that V51 uses fewer resources overall**. A token-count bag cannot solve this grammar because every possible observation contains the same token multiset; a fixed V50 codebook reader refuses a separately relabeled codebook. The benchmark remains synthetic and a human-specified affine/GF(2) downstream solver still handles every task.

Other explicit limitations: action identities are privileged and complete; state transitions are single disjoint swaps; teacher eligibility filtering relies on privileged simulator state; key roles are ordered; codebooks are just renamed instances of the same latent grammar; the selection rule and budgets have been tuned on repeatedly used development seeds; no protection against unobserved unknown mechanisms or undetectable false bridge feedback; source weights are **not updated** so shared-weight retention has **not** been tested; no cumulative pretraining cost advantage; historical V46 Python 3.12/Torch 2.15 reproducibility and full GitHub CI remain unresolved.

## Next properly controlled experiment

V52 should **stress the inferred grammar**, not merely rename tokens: permit non-swap and multi-token conditional actions, change pairing and key grammar across episodes, compare a learned content/relationship parser against this strong symbolic V51 baseline, and count every query and verification operation. It must refuse unsupported mechanisms. Preregister the protocol on development evidence **before** protected evaluation. Do not use any sealed seed at this stage and do not merge PR #26.

## Reproduction

```bash
python -m unittest discover -s tests -v
python -m scripts.benchmark_v51_discovery_dev --actions 256 --verifier 64 --output artifacts/v51_main_dev.json
python -m scripts.audit_v51_feedback_noise_dev --output artifacts/v51_noise_dev.json
```

Raw full canonical stages: `docs/research/V51_MAIN_256_64_DEV_2026-11-11.json`. Budget sweep summary with per-seed failure reasons: `docs/research/V51_BUDGET_SWEEP_COMPACT_DEV_2026-11-11.json`. Corruption results: `docs/research/V51_NOISE_SINGLE_BIT_DEV_2026-11-11.json`. Compact scorecard: `docs/research/V51_DISCOVERY_COMPACT_DEV_2026-11-11.json`.
