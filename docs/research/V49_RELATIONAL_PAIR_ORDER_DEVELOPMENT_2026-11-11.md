# V49 development — antisymmetric token-pair reasoning, with identical token bags

**Verdict: controlled positive result for the new synthetic RELATIONAL BENCHMARK, negative result for PRETRAINED TRANSFER.** The 260-parameter token-pair scratch reader generalizes across unseen four-group permutations, but a pretrained Transformer still loses to matched scratch controls. No original Mentra zero-rehearsal, lower-cost continual-learning breakthrough. Development only: seeds **64701, 64702, 64703**, already used repeatedly in prior V46–V48 work. Protected 64801–64805 untouched. Do not merge PR #26.

## Scientific question and critical leakage controls

V48's perfect 132-parameter bag-of-token-IDs baseline revealed its benchmark could be solved without token order. Here each synthetic observation consists of **four ordered two-token pairs**, with a distinct two-token vocabulary for each of four factors. The value of a factor is the order of its two member tokens. Each of the 16 factor states has **exactly the same eight-token multiset** {8,9,10,11,12,13,14,15}; position-agnostic token counts provably contain zero information about any factor. Twelve out of 24 whole-pair permutations form the development-action/verifier training layout; the remaining disjoint 12 permutations are a heldout **layout test only**, chosen before reading outcomes and independent of the factor bits. Both sides cover every pair in every group slot. Pair order changes between samples but not when a named action flips one factor.

The teacher-based **observation generator** reconstructs four hidden factors from existing V46 synthetic source sentences and encodes them into member-token orientation. The neural reader sees ONLY resulting eight-token observations, **named action identities**, and 512 one-bit same/different verifier comparisons. The source's original factor bits are NEVER passed to reader training, optimizer updates, graph-anchor creation or layout selection; they are used in generating the environment (as in V46) and in post-training scoring audits. Action-triplet involutions, no heldout four-factor-state leakage, and pairwise feedback parity were checked. An exact fixed 8-token multiset ensures all bag inputs are indistinguishable. The bag reader now **sorts its inputs before summing** to eliminate otherwise detectable floating-point reduction-order differences. In addition to byte-identical checked native source modules, 23 new regression tests cover contradictions, protected-seed refusal, disjoint permutations, unsupported tokens and source immutability.

## Arms and resources

Each development seed receives the same **512 sampled action triplets** (1,536 token views) and **512 verifier equality bits**. An inferred graph selects a single connected component per factor, never orients disconnected states using truth. Training for 100 updates uses **25,600 repeated pseudo-anchor presentations** (four factors x64 minibatch x100), not 25,600 distinct teacher labels. The existing task-fitting procedure requests **8 current-task labels ×6 tasks=48 queries** under its engineered affine/GF(2) hypothesis family. None of the factor readers receives these current-task labels. The source AGENT decoder is trained 200 AdamW steps when the pretrained arm is needed; old source predictions and native weights are then frozen, not updated.

1. **Bag scratch (132 trainable scalars):** identity-embedding sum. Its output is strictly permutation-invariant.
2. **Position-weighted scratch (132):** same token embedding capacity but each position contributes a signed positional moment. Changes token order, not explicitly a pairwise interaction.
3. **Compact explicit pairwise scratch (260):** a learned 4×8×8 antisymmetric token-pair table plus four biases, with no hardcoded member-token pair assignment. Direct nonzero gradients at zero. The fixed supported eight-token vocabulary is an engineered privilege.
4. **Frozen random-native order features (104):** trainable linear projection of read-only native token features, plus fixed position moment. Scratch network has random frozen weights, not full neural scratch training.
5. **Source-pretrained native order (104):** identical readout, but old AGENT source-trained native features; +200 source updates.
6. **Frozen random-native bilinear interactions (2,308):** antisymmetric bilinear interaction between native token features, enabling genuine pairwise dependence.
7. **Source-pretrained native bilinear interactions (2,308):** identical bilinear readout but 200-step source-trained native features. Both native variants get the same unlabeled feature-calibration rows from only training-action/verifier observations. All 7 arms have identical training records and factor optimizer steps.

**Important fairness limit:** Source pretraining was conducted in V46's *original 8-token noun/voice/verb/negation/tense grammar*, while the new V49 factor domain is deliberately re-encoded into an 8-token pair-order grammar. Failure to transfer here is an **out-of-domain transfer** result; it does not prove that AGENT pretraining harms all later tasks. The purpose of matched native arms is to test whether it *helps* this transfer; it did not.

## Main results — 100 factor updates, three development seeds, unseen 12-pair-permutation split

All scores are **correct / answered**, out of **1,920 possible new-skill predictions**. 0 answered means abstention, NOT 1,920 incorrect answers. A complete chain requires all six tasks to cover and answer all 128 test examples correctly in that seed.

| Method | New correct / answered | Complete chains | All four factor recoveries, up to sign, out of 384 each |
|---|---:|---:|---|
| Bag scratch (132 params) | **0 / 0** | 0/3 | [206,206,206,212] |
| Position moment scratch (132 params) | **928 /1,024** | 0/3 | [384,353,348,338] |
| **Explicit pairwise scratch (260 params)** | **1,920 /1,920** | **3/3** | **[384,384,384,384]** |
| Frozen random-native order (104 params) | 446/512 | 0/3 | [345,343,347,324] |
| Source-pretrained native order (104 params; +200 source steps) | 0/0 | 0/3 | [225,252,248,243] |
| Frozen random-native bilinear (2,308 params) | 1,360/1,536 | 0/3 | [373,354,343,361] |
| Source-pretrained native bilinear (2,308 params; +200 source steps) | 136/256 | 0/3 | [214,240,243,275] |

Source-trained and random-native feature bilinear readers are **the SAME architecture/parameter count/budget**. The random-native arm nearly solves the development-seen permutation configurations but degrades on the excluded permutations; the pretrained native arm performs much worse. Explicit raw pairwise inductive bias consistently generalizes to the disjoint permutation set.

## Development-only learning curves

| Factor steps | Bag scratch | 132-param position moment | 260-param pairwise scratch |
|---|---:|---:|---:|
| 20 | 0/0 | 0/0 | 445/512; 0/3 chains |
| 50 | 0/0 | 253/384 | 1,520/1,536; 1/3 chains |
| 100 | 0/0 | 928/1,024 | **1,920/1,920; 3/3** |
| 200 | 0/0 | 1,896/1,920; 2/3 chains | **1,920/1,920; 3/3** |

The additional 200-update bilinear native experiment did not rescue pretrained features: **61 correct /128 answered**, 0/3 chains; random-native bilinear **1,360 correct /1,536 answered**, 0/3 chains. These 200-step controls are development-only posthoc analysis; no heldout sealed cohort has been opened.

## Interpretation and what is NOT established

- This benchmark provably defeats an order-agnostic bag baseline and rewards **ordered-token pair evidence**. It is still a human-designed lexical codebook: the learner need only recognize the order of unique token identities, not understand natural language or discover latent roles without action names.
- The pairwise reader has an explicit antisymmetric order inductive bias. Its success is **not** a scientific proof that Mentra invented a relational representation without researcher-provided structure.
- The native bilinear comparison limits the risk that the pretrained loss is merely caused by using an inherently nonrelational native readout. Even with matching pairwise capacity, frozen source-pretrained native features are worse than frozen random features on this new observation codebook.
- Frozen source weights protect old AGENT skill by construction. No shared-weight plastic retention, no bounded-memory lifelong learning, no zero-cost future adaptation, and no demonstrated marginal/cumulative advantage over scratch have been observed.
- This tiny synthetic eight-token domain, fixed token IDs, four named actions, supplied graph-equivalence teacher and engineered GF(2) solver do NOT establish general reasoning, causal discovery, or broader intelligence. The historical V46 runtime/checkpoint discrepancy remains unresolved.
- Heldout **layout permutations** were separate but deliberately not sealed independent seeds. The three development seeds and many architecture choices were examined during iterative research; score improvements should not be interpreted as independent confirmation.

**Decision:** retain the 260-parameter pairwise scratch reader as the new hard control. Next build a *context-conditioned relational codebook* with changing token identities and multi-token dependencies (e.g., key-conditioned orientation), such that fixed lexical pairing no longer suffices. Pre-register development and sealed seeds and paid resource budgets before assessing transfer. Keep PR #26 draft, unmerged, and do not open any protected V46 cohorts.

## Exact-source reproduction (development-only)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_v49_relational_dev --seeds 64701 64702 64703 --steps 100 --output artifacts/v49_100.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_v49_relational_dev --seeds 64701 64702 64703 --steps 200 --arms bag_scratch order_moment_scratch pairwise_order_scratch --output artifacts/v49_200_scratch.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_v49_relational_dev --seeds 64701 64702 64703 --steps 200 --arms native_bilinear_random native_bilinear_pretrained --output artifacts/v49_200_native.json
```

As before, PyTorch CPU timing fields can vary. Compare scores, coverage, stages, factors, seed guards and cost counters. Local Python 3.13.5, PyTorch 2.10.0+cpu; not the archived historical pinned V46 runtime. Hash-verified original V46/V47/V48 Python sources included in the evidence bundle; full original repository CI not run.
