# Mentra native neural learning: vocabulary readout and role-transfer diagnostic

**Date:** 2026-11-12. **Status:** completed TWO DEVELOPMENT SEEDS, NEITHER arm mastered the full learning requirement. Engineering change is useful; scientific transfer remains **UNPROVEN**. This is an experimental improvement on the genuine `MentraLM`, not the official V0.3 weights (these are absent from GitHub).

## Why this change is necessary

The original modular learner froze the base Transformer **and its byte-vocabulary projection**. The previous smoke tests trained output `Y` and verified weight immutability/restart, but never established reliable free-running language capability. A test of active/passive actor and recipient binding with an untrained frozen base exposed near-chance accuracy on held-out answers; simply adding more tasks to that architecture would only confuse learnability with transfer.

Each **new** skill now receives an optional, trainable rank-16 logit correction to the frozen output head (`d_model → 16 → 256`, with the last projection initialized to zero). This is still neural training on the original Transformer, not retrieved facts or hand-coded answer rules. It adds trainable parameters and cannot by itself establish compositional understanding. The hidden residual low-rank adapters and optional gates reusing older adapters remain unchanged. V1 checkpoints load **bit-identically** with `readout_rank=0`; new exports use the V2 schema and store the rank. Resuming a legacy checkpoint without specifying `--readout-rank` automatically retains its rank zero. The CLI defaults to rank min(16, d_model) for new models (16 for all reported runs).

Other correctness fixes: fail closed when resuming an older unqualified experiment unless explicitly in an exploratory `--allow-unqualified` run; reject manifest dataset paths outside the manifest directory; retain the existing strict skill-name, immutable-base/old adapter and free-generation validation gates.

## Measured learning diagnostic

Original MentraLM, 2 causal blocks, `d_model=48`, 4 attention heads, 88-byte context, CPU PyTorch 2.10.0, two threads. This is a **newly initialized original model**, not V0.3: it receives **500 unsupervised next-byte pretraining updates** on TRAIN-only active/passive English sentences. There are 10 person names × 4 action verbs × 2 voices, all paired ordered actors/recipients, 720 sentences. Deterministically shuffled into **504 training / 72 validation / 144 final held-out sentences** with no identical source sentence crossing splits. All names/verbs are seen during training; evaluation requires unseen combinations only. The two question-answer skills are:

- **Old:** identify who performed the action, including passive voice (`Who acts?`).
- **New:** identify who received the action, including passive voice (`Who receives?`).

Each role uses 350 current-skill updates, batch 16, AdamW LR 0.015, rank-8 hidden adapters, rank-16 vocabulary readout and 90% validation free-generation gate. First train the actor skill, then take **bit-identical clones** of that pre-training/old-skill portfolio and vary *only* whether previously learned adapter features are reused during recipient learning. A third "scratch new-only" arm lacks the old skill and is **NOT an equal-capability portfolio**. The test split is evaluated only after training in each arm; the original older skill is rescored after the new update. CPU time and weights are recorded; independent model source-training time is charged separately.

| Seed | Actor held-out exact | Recipient WITH reuse | Recipient WITHOUT reuse | New-only scratch recipient |
|---:|---:|---:|---:|---:|
| 722 | 29/144 = **20.1%** | 44/144 = **30.6%** | 20/144 = **13.9%** | 20/144 = 13.9% |
| 723 | 101/144 = **70.1%** | 37/144 = **25.7%** | 49/144 = **34.0%** | 49/144 = 34.0% |

The old actor held-out predictions and model weights remained exactly unchanged after learning the new role in both equal-capability arms. **But old actor validation was only 18.1% / 69.4% respectively, below the 90% qualification threshold. None of the three recipient arms met 90% either.** Thus the staged role-learning benchmark **would be refused by the normal product qualification gate**. The direct development-only test deliberately measures failed runs, not a released student.

### Interpretation and limits

- **No verified transfer:** reuse helped on seed 722 and *hurt* on seed 723. No robust sign across seeds; two repeatedly inspected seeds are not independent confirmation.
- **No mastery and no general AI claim:** both skills were supervised; two roles in one controlled sentence family do not meet five new skills / two unrelated rule families. No novel words or mechanism; actor skill was itself unqualified.
- **No production checkpoint:** only ephemeral random-init base models trained using known-split generated text, never the absent official V0.3 weights. No official weights are promoted.
- **Parameter overhead:** 6,400 adapter parameters for the first skill, 6,401 for the second, in addition to the 73,152-parameter base; this is incremental memory, not proof of improved total compute/memory versus full scratch.
- **No hidden replay:** recipient task optimizer receives recipient train data only. Old labeled actor data are not replayed, but the same training sentences describe the new role. The old adapter remains frozen and its outputs invariant by construction.
- **Qualifying early checkpoints:** no arm passed; all ran 350 updates. Therefore there is no evidence of lower label cost at equal mastery.
- **Cost boundary:** CPU training times are measured but do not include all preprocessing/evaluation; source pretraining must always be charged in any total-cost comparison.

## Verification and reproduction

`OMP_NUM_THREADS=2 python -m unittest discover -s tests -p 'test_*.py' -v` → **21/21 PASS**, including 10 pre-existing native tests, backward-compatible V1 checkpoint loading/resume, actual new readout gradients, freeze and old-output invariance, dataset path rejection, unqualified-resume refusal, complete sentence split disjointness, deterministic controlled task semantics, and batched-generation outputs matching the original greedy decoder.

`OMP_NUM_THREADS=2 python -m scripts.benchmark_continual_transfer_dev --seeds 722 --output artifacts/role_binding_dev_722.json`

`OMP_NUM_THREADS=2 python -m scripts.benchmark_continual_transfer_dev --seeds 723 --output artifacts/role_binding_dev_723.json`

The benchmark batches same-length prompts only for *read-only* free-running evaluation, with outputs tested against the single-prompt baseline; it does **not** change training or generation semantics. Both raw result JSONs are preserved with source/checkpoint metadata, by-voice scores, training labels, stage costs and all relevant limitations. We did **not** evaluate the reserved V46 seeds `64801–64805`, merge speculative model claims or invoke GitHub Actions.

## Next decision

The next experiment must first reliably QUALIFY the first language skill on disjoint combinations, then hold it constant while comparing **reusable neural representations** against matched no-reuse and full-model scratch portfolios. Do not add five more skills to an unqualified first stage. Once first-stage learnability is achieved, extend to unfamiliar syntax and independent rule families and compare decreasing all-in learning costs. Avoid another verifier-only branch.
