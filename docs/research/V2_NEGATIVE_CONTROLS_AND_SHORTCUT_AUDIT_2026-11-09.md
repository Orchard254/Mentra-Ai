# Mentra V2 negative-control and shortcut audit
Date: 2026-11-09  
Status: **read-only baseline evidence, no neural experiment authorization**

## Why this was required
Earlier Stage A design named a "shuffled_target_pretrain" arm but did not implement its data corruption. An uncontrolled negative arm could receive different input coverage, sample counts, or label marginal frequencies, making any later purported learning advantage uninterpretable.

**New files:** mentra/relation_study_v2_controls.py and tests/test_relation_study_v2_controls.py. The implementation uses the exact V2 train-law set, never evaluates publicly reserved laws, imports no optimizer and never runs neural training.

### Matched corrupted-label control (future training arm, not yet run)
The 10,368 canonical training keys are grouped by demonstration count (3 or 6) and geometry ID (g0–g3), eight strata of exactly 1,296 cases. Each stratum has **108 instances of every one of 12 target classes**. For a given prospective seed, a fixed SHA-256-seeded random permutation shuffles **only** the target labels *within* that stratum. Demonstration input/output triples, query pair, training-case identity and epoch shuffling remain unchanged. Targets are stable for each key across epochs. This is not a simple learnable global label remapping. Labels from selection or reserved-law keys are forbidden.

Local deterministic preflight: for exploratory seed 5201, **886/10,368 (8.55%)** of corrupted targets happen to equal the real target; for seed 5202, **891/10,368 (8.59%)** do. Both preserve all eight exact target-class histograms. Future trained arms must be matched on the **same seed, batch ordering, epoch budget, model initialization, learning-rate schedule and CPU settings**; the current research proposal does not yet select an optimizer. A control arm with randomly corrupt labels should not be described as a trained "unrelated meaningful representation"; that needs a separate genuinely unrelated-pretraining dataset and arm.

## Pure algorithmic development baselines, no trained model
All 1,536 **development-only** cases on 16 held-out coefficient pairs, with g0/g1 familiar layouts and h0/h1 novel layouts. The analytic oracle infers coefficients from the demonstration triples (no rule ID) and uses an algebraic next-target formula. A separate task-signature memory sees only the 10,368 **training** examples. It abstains if no exact signature matches.

| Training-free control | Overall | Familiar layout g0/g1 | Novel layout h0/h1 |
| --- | ---: | ---: | ---: |
| Exact symbolic relationship solver | 1,536/1,536 (100%) | 768/768 (100%) | 768/768 (100%) |
| Copy last demonstration's output | 240/1,536 (15.63%) | 180/768 (23.44%) | 60/768 (7.81%) |
| Mode of demonstration outputs | 207/1,536 (13.48%) | 100/768 (13.02%) | 107/768 (13.93%) |
| Constant 'a' (class 0) | 128/1,536 (8.33%) | 64/768 (8.33%) | 64/768 (8.33%) |
| Exact source-training signature lookup | **0/1,536 coverage; all abstained** | 0/768 coverage | 0/768 coverage |

The strong copy-last control on **familiar** layouts is a concrete benchmark shortcut: a neural student's known-layout score slightly above chance is not enough to establish inference. Scoring must be stratified; don't infer novel-rule generalization from a weighted overall accuracy alone.

**Interpretation limits:** A zero-shot source-trained neural student has not been tested. Exact state lookup's abstention does not imply every nonparametric or approximate nearest-neighbor shortcut would fail. The symbolic oracle is an upper reference, not evidence that Mentra learned. The V2 split's public reserve is not cryptographically sealed and must not be used for confirmatory claims.

## Verification
Isolated local test workspace (Python 3.13.5, PyTorch 2.10.0+cpu) passed **50/50 targeted tests** after adding five new controls tests. This workspace is not the full GitHub repository checkout. Both new GitHub files have exact Git blob hashes matching the locally executed source. GitHub Actions remains manual-only due to exhausted account credits; no Actions run was requested.

**Next decision:** Stage A can now *propose* a properly matched corruption negative arm. Still missing before optimizer authorization: privately held terminal test, real optimizer/LR preregistration, matched unrelated-pretrained representation control, actual training-batch provenance at optimizer boundary, seed-level cost recording, and owner approval. Stage A zero-shot transfer and Stage B continual retention cannot be conflated. Frozen Foundation V1 gates, thresholds, checkpoints and historical adjudications remain unchanged.
