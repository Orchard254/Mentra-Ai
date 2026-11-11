# Mentra V50 — Context-conditioned token-pair binding (development experiment)

**Date:** 2026-11-11  
**Verdict:** **Positive on a narrow compositional binding task; NO evidence for pretrained transfer advantage or autonomous conceptual understanding.**  
**Source:** Verified V46/V47 dependency subset plus V49 source, developed in Python 3.13.5, PyTorch 2.10.0+cpu; original full GitHub CI and historical pinned runtime remain unverified.  
**Dev cohort:** V46 historical development seeds `64701`, `64702`, `64703`, reused intentionally for diagnosis. No sealed seeds.

## Problem and fixed design

V49 showed that a stable dictionary of ordered token pairs can solve heldout positional permutations, making static pair lookup a shortcut. V50 makes the **semantic binding conditional on a four-token key permutation**. Every observation is exactly 12 IDs: four distinct key IDs `20..23` (a permutation), then four physical pairs of eight IDs `8..15` (each pair internally oriented and the pair blocks independently permuted). The entire 12-ID multiset is **identical for every factor state and every key**. Context key position *j* identifies which physical pair carries semantic factor *j*. Which pair encodes a factor can change from row to row.

Twelve of 24 key permutations and twelve of 24 payload block permutations are allocated to training; the other twelve each are reserved for heldout development evaluation. Both partitions are fixed before model fitting; **no permuted test example is part of the action, verifier or feature-calibration pools**. The realized test examples cover 9, 10 and 9 unique heldout key permutations for the three seeds, respectively; across the cohort all 12 heldout key permutations occur. Key choice depends on source actor/patient identity (stable under all four factor actions), **not** on factor-state bits. Original V46 factor-state exclusions are preserved for every action/verifier training source, then rechecked after encoding.

The learner receives **512 sampled action-labelled triplet records** plus **512 one-bit verifier comparisons** per seed (these are sampled records, not guaranteed 512 unique actions). A parity graph infers partial, up-to-global-sign factor targets from these supplied signals; disconnected components are not silently oriented. The downstream six-task **engineered affine GF(2) solver** receives eight labeled current-task examples per skill, **48 across six skills**. Diagnostic state truth is used solely in simulator construction and final scoring; it never enters graph anchor fitting or readout gradients.

## Canonical 100-step results

| Reader | Correct / answered / 1,920 | Six-task chains | Trainable reader values |
|---|---:|---:|---:|
| Bag of 12 token IDs (no order) | 0 / 0 / 1,920 | 0/3 | 132 |
| Static pair-order decoder (key ignored) | 446 / 768 / 1,920 | 0/3 | 260 |
| No-key physical orientations (24 params) | 60 / 128 / 1,920 | 0/3 | 24 |
| Key-conditioned binding (24 params) | 1920 / 1920 / 1,920 | 3/3 | 24 |
| Frozen random-native attention (208 params) | 64 / 128 / 1,920 | 0/3 | 208 |
| Frozen pretrained-native attention (208 params) | 131 / 256 / 1,920 | 0/3 | 208 |

Every denominator is 1,920 possible downstream new-skill predictions (5 tasks ×128 heldout examples ×3 seeds). A model with zero answers **abstained**; it did not answer 1,920 incorrectly. Source AGENT remains 128/128 test correct per seed and its parameters stay frozen for the V50 factor learner.

## Causal ablations and learning curves

- A parameter-matched **24-parameter no-key** reader uses the **same engineered physical pair-orientation features, same graph feedback, 100 optimizer updates and same AdamW learning rate**, but is forbidden from reading the context key. It scores **60 correct out of 128 answers, 0/3 chains** versus **1,920/1,920, 3/3** for the 24-parameter keyed learner. Thus the key-dependent binding is responsible within this engineered representation, rather than just model size or token-pair orientation.
- At **20** optimization steps, keyed binding yields **1890/1920** correct/answered and **2/3** chains. At **50**, it reaches **1920/1920**, **3/3**. This is **NOT** evidence of cheaper future sequential skills: all four factors are learned once from the same privileged action/verifier pool and the downstream tasks are solved by a separate supplied rule-family learner.
- A static pair-order reader ignores key tokens and reaches **446 correct /768 answered**, 0/3. A sorted bag-of-IDs reader is exactly invariant to token permutations and correctly abstains. Both are valuable negative controls.
- Stronger frozen-native content attention does **not** solve the task. Source-pretrained-native scores **131 correct/256 answered, 0/3** at 100 factor steps; 200 steps drop to **0 correct/0 answered, 0/3**. Frozen-random-native at 200 steps gets **276/384**, 0/3. These arms are imperfect controls: the source model was pretrained on an **eight-token grammar** and V50 feeds 12 tokens through its internal blocks with positional indices modulo eight. Their failure therefore does not isolate pretraining from input-domain mismatch.

## Costs and privileged inductive biases

The successful reader has **24 trainable values**: a learnable 4×4 key-code-to-physical-pair matching matrix, four channel gains and four biases. **It does not learn token-pair orientation from scratch.** Its `orientations()` function explicitly encodes the four researcher-supplied physical token pairs and checks which of each pair appears earlier. Source models are frozen (no shared-neural-weight continual learning). This is a successful **learned key-conditioned routing/binding**, not learned semantic grammar, general reasoning, or automatic concept discovery.

At 50 updates, graph fitting makes **50×48×4 = 9,600 pseudo-anchor presentations**, which are repeated gradient presentations of prior evidence, NOT 9,600 new paid verifier labels. All arms draw from the same 512 action records, 512 verifier comparisons and 48 downstream task labels per seed. On-source-native arms also charge **200 original AGENT pretraining updates**, plus calibration observations; scratch readers pay none. Inference/memory/runtime costs are still separate and must not be collapsed into optimizer-step counts. The no-key matching control charges the same 24 trainable values and updates as the successful keyed reader.

## Safety, source fidelity and follow-up

The new tests check unseen-key/payload split disjointness, identical token bags, origin-stable key actions, factor-state exclusions, source preservation, matched parameter counts, nonzero learning gradients, correct refusal of unsupported inputs and protected seed denial, contradiction detection, and no-key ablation failure. **Known limitation:** a false parity bridge can corrupt a graph component without producing a detectable contradictory cycle; stronger noise tests remain future work.

**Generalization is not yet independently demonstrated.** The three V46 development seeds have been reused in V46–V50. V50 architecture was selected after V49, and its test-only key permutations share the same toy codebook. The separately locked V46 evaluation cohort `64801–64805` was never opened. The archival V46 Python 3.12.14/PyTorch 2.15 zero-coverage discrepancy is unresolved under local Python 3.13/PyTorch 2.10; full original repository CI remains unverified.

**Next falsifiable stage:** remove hard-coded token-pair identities and compare learned, content-dependent relation discovery under *new* codebooks, mixed cue families and noisy feedback. Keep the no-key 24-param control, a learned static-pair baseline, pretrained-vs-scratch comparison and complete resource accounting. Do **not** claim progressive learning efficiency or original Mentra continual-learning breakthrough on these results.

## Reproduction

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -q
OMP_NUM_THREADS=2 python -m scripts.benchmark_v50_context_dev --steps 100 --output docs/research/V50_CONTEXT_BINDING_MAIN_100_DEV_2026-11-11.json
OMP_NUM_THREADS=2 python -m scripts.benchmark_v50_context_dev --steps 50 --arms no_key_matched context_key_binding --output docs/research/V50_CONTEXT_BINDING_CURVE_50_DEV_2026-11-11.json
```

The canonical JSONs contain complete per-seed records, component sizes, action/verifier budgets, per-stage scores and CPU process times. Reproduction should compare scientific/cost fields separately from naturally varying elapsed CPU time.
