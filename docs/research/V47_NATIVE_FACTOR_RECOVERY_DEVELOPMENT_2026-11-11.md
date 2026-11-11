# Mentra V47 — Native factor-reader recovery: DEVELOPMENT ONLY

**Date:** 2026-11-11. **PR:** #26, research branch only; **DO NOT MERGE**. **Status:** a strong *local source-derived reconstruction* result, **not yet confirmed on the exact original private Git checkout**, not a general-intelligence breakthrough.

## Decision and hypothesis

The external reviews correctly challenged two native loss properties: (1) a twice-applied involutive toggle restores the *identical input*, making the deterministic restored-input penalty zero; (2) the exact zero-output vector is a first-order stationary point of the symmetric action/binary/equivalence objective. These are not by themselves proof of the original pretrained collapse. Rather than expanding V40's unsuccessful model selector, V47 directly addresses the V46 pretrained native factor-reader failure.

The hypothesis was that AGENT source training does **not destroy** verb, negation and tense information; instead, its distribution across native hidden dimensions makes gradient-based factor-reader training poorly conditioned. Input-action experiments can identify factor-sensitive token positions *without supplying factor-state bits*. Train-only normalization makes those features accessible. A signed consistency graph can derive provisional factor orientations from the *existing* 512 action triplets plus 512 same/different verifier labels without purchasing any extra true factor labels.

## Source provenance and strictly limited claim

The initial baseline and V47 ablations were executed on a local, manually reconstructed mirror of the GitHub code at `317134bd0ae0377fc40a6ec6f0202678449e64dc`. Source paths reviewed included `mentra/model.py`, `mentra/native_relational_chain.py`, `mentra/native_lora_factors.py`, `mentra/native_intervention_factors.py`, `mentra/native_verifier_feedback_v46.py` and `mentra/native_factor_sidecar.py`. The mirror uses matching one-block 24-dimensional causal attention, source AGENT supervision, 200 source steps, the V46 512/512 triplet/feedback generator, four-output factor head and six-task affine GF(2) downstream solver. **It is not byte-for-byte the same repository environment**; no independent full-repo CI was run.

Its native factor baseline closely reproduces V46's voice-only factor collapse; the mirror's *downstream* original pretrained arm partly answers one seed, unlike V46's archived 0/1,920 coverage. This discrepancy is explicitly preserved: **the downstream improvement has not yet been verified in V46's exact original implementation**. The new integrated source and runner are committed separately for that decisive test. All three historical V46 **development** seeds 64701–64703 were used in building/inspecting these ablations. Fresh-protected V46 seeds 64801–64805 were **not** run.

## Checkpoint readability: factor information remains accessible in principle

A diagnostic fitted **teacher-labeled linear ridge probes solely for analysis**, not as part of the factor-training objective. For each source checkpoint 0, 20, 80 and 200, train-only fitted probes on four factor token positions, or the full final-normalized token sequence, recovered **128/128 per factor** on test in each of three development seeds. In contrast, a readout based on *uniformly averaging* the final hidden token sequence degraded strongly after source pretraining, often near chance for verb, negation and tense.

The ridge probe's factor bits **are additional diagnostic supervision**. Its perfect accuracy demonstrates that information is linearly readable, **not** that Mentra learned factors autonomously. The learned factor reader below uses only input-action identities and 512 existing yes/no verifier feedback labels; no teacher factor bits enter its optimizer.

## Source-derived mirror full ablation: three inspected development seeds

Each factor contributes 128 heldout predictions per seed; denominator across all four factor channels and three seeds: **1,536**. Each score is evaluated **up to one global sign reversal per factor**.

| Factor reader / objective | Total right /1,536 | Seeds with 4/4 full factor recovery | Factor training steps /seed | Trainable factor readout values |
|---|---:|---:|---:|---:|
| Original pretrained V46 loss, attention pooling | 1,015 | 0/3 | 300 | 512 |
| Pretrained pooled + graph anchors | 1,002 | 0/3 | 50 | 512 |
| Pretrained action-localized + graph, *no* normalization | 1,021 | 0/3 | 50 | 100 |
| Pretrained normalized/action-localized + original V46 loss | 1,477 | 2/3 | 50 | 100 |
| **Pretrained normalized/action-localized + signed-graph anchors** | **1,536** | **3/3** | **50** | **100** |
| Pretrained normalized/action-localized + graph and original loss | 1,536 | 3/3 | 50 | 100 |
| Scratch normalized/action-localized + signed-graph anchors | **1,536** | **3/3** | 50 | 100 |
| Original scratch V46 loss | **1,536** | **3/3** | 300 | 512 |

The clean ablation identifies both feature conditioning and graph-derived direct first-order supervision as contributing to robust pretrained acquisition. Simply adding more steps to the unconditioned original objective did not rescue the collapsed channels. The scratch+repair arm performs equally well; **no intrinsic pretrained transfer advantage is established**.

The new position locator computes, for each of four named actions, which input token index changes most specifically under that action. It discovered positions `(1,3,5,6)` on 3/3 development seeds without reading true factor values; the action identities and tokenized input structure remain privileged *supplied* information. Per-token native feature mean/std are fitted only on about 380–412 **unlabeled factor-training pool tokens**, never validation/test. Every normalized reader has 100 trainable projection values vs original 512, but the position-selection rule/normalization statistics and graph anchors consume additional memory and compute.

## Six sequential tasks: source-derived mirror, same three dev seeds

Using 8 current-task pointer labels for each of 6 tasks (48 if all tasks eligible) and the project's *engineered affine-GF(2)* downstream learner:

| Arm | Complete 6-task chains /3 | New 5-task correct /1,920 | New 5-task covered /1,920 | Source + factor SGD steps/seed |
|---|---:|---:|---:|---:|
| Original pretrained V46-style baseline | 0 | 264 | 384 | 500 |
| **Pretrained V47 reader** | **3** | **1,920** | **1,920** | 250 |
| Original scratch baseline | 3 | 1,920 | 1,920 | 300 |
| **Scratch V47 reader** | **3** | **1,920** | **1,920** | **50** |

**Important:** The original V46 GitHub study reports 0 answered for all three pretrained seeds. The mirror's 264 answered is a downstream implementation mismatch. **Do not replace or reinterpret V46's official negative result with this table** until the exact-repository runner is executed. Old source-task AGENT scoring stays 128/128 in the local mirror but preservation is by **frozen native parameters**, not continual shared-weight plasticity. Old task examples are not rehearsed with labels during factor training, but the symbolic downstream class and action IDs are supplied.

## Costs, graph integrity and other limitations

- Each pretrained development seed pays 200 AGENT source optimizer steps and source supervision; scratch does not. Every arm receives the same V46 factory pools of **512 action-ID-labeled triplets** and **512 same/different verifier-label bits**. An action ID is not a hidden factor-state label, but it *does* name which channel should flip.
- V47 graph reader runs 50 optimizer steps, 4 ×64 pseudo-orientation presentations per step = **12,800 extra anchor appearances**, plus signed graph preprocessing of 2,560 edges per seed, around 380–412 unlabeled calibration states, and stored connected-component memory. Its 100-parameter reader is smaller than baseline, but total source+factor SGD steps are **250 pretrained versus 50 scratch**, so this is *not* decreasing total cost relative to the strongest scratch method.
- Components of the signed evidence graph have unknown global sign, and disconnected components cannot be oriented against one another. The largest verified component per channel covers around 60–66% of the 256 original training rows in these seeds; no disconnected row is silently assigned a pseudo label.
- Contradictory cycles are rejected, while a false bridge-edge verifier label may escape contradiction checks and bias an entire component. That was discovered while developing a deliberately failing test and is now a regression-tested limitation.
- The source Transformer stays frozen, the six-task downstream laws are engineered symbolic parity, and neither true open-world concept discovery nor zero-forgetting shared neural plasticity is demonstrated. Five sequential new skills are evaluated, but marginal costs do not progressively decline per skill. No native Transformer continual-learning breakthrough is claimed.

## Reproducibility and exact-checkout next gate

Local CPU: PyTorch 2.10.0+cpu, torch threads2. **29/29 V47 source-derived mirror tests pass**. Nine additional exact-checkout integration tests exist but **were skipped locally because the authentic V46 native modules are not present**, including injected contradictory feedback failure, heldout state exclusion from factor graph, protected-seed checks, source-native parameter immutability, no true factor labels in optimization, zero-output gradient comparison, graph bridge ambiguity, and one full 50-step pretrained factor-head recovery test.

The research branch contains:

- `mentra/verifier_graph_v47.py`: signed consistency graph and direct pseudo-orientation optimization, contradiction refusal.
- `mentra/native_factor_recovery_v47.py`: native source reader, action-inferred token localization, train-only normalized representations, explicit 50-step cost and a V46 **exact-repository development-run entry point** guarded against sealed seeds.
- `tests/test_verifier_graph_v47.py`, `tests/test_native_factor_recovery_integration_v47.py`: standalone graph gates and exact-checkout native V46 integration gates. Additional mirror-only regression tests are preserved in the evidence ZIP, not committed as dependencies on nonexistent repo files.
- `scripts/benchmark_native_factor_recovery_v47.py`: small CLI importing the native V47 integrated runner. The full source-derived mirror and raw local data are in the downloadable evidence package, not substituted for original repository files.

**Required to declare the V46 pretrained failure actually repaired:** run `python -m mentra.native_factor_recovery_v47 --output artifacts/v47_native_dev.json` in a real checkout of this branch; run all native tests and `scripts/diagnose_native_v46_checkpoints.py` on the exact dependencies; independently reproduce 3/3 complete V46 chains and preserve AGENT accuracy against fresh scratch/normalization controls. Fix any mismatch without opening fresh seeds. Then lock and evaluate untouched confirmation seeds once. No merging PR #26 or claiming full breakthrough before those gates.
