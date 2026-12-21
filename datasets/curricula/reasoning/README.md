# Mentra Dataset 01 — Six-Phase Reasoning

This directory is the canonical destination for Dataset 01. The full corpus is prepared
and audited, but **its JSONL records are not yet committed here**. Do not train from this
directory until the complete train, development, held-out test, quarantine and quality
files are present and their hashes match the manifest.

## Canonical corpus being integrated

- Training: 1,664 complete trajectories.
- Development: 320 complete trajectories.
- Held-out test: 400 source-document-held-out trajectories.
- Quarantine: 18 incomplete records missing Phase 6.
- Factual review queue: 32 training-only records (duplicates by record ID are intentional).

The split unit is the source document: 21 training, 4 development and 5 held-out test
documents, with zero cross-split document overlap.

## Six supervised phases

1. Intent Recognition
2. Conceptual Analysis
3. Step-by-Step Reasoning
4. Comparative Analysis
5. Validation
6. Final Answer

Dataset 02 / QUEST remains a later training stage and is not included here.

## Context requirement: 8,192 tokens

The frozen 4,096-token Mentra BPE tokenizer was used to audit all 2,384 complete
trajectories using the question, six phase labels and all complete phase bodies,
including BOS/EOS.

| Measure | Tokens |
|---|---:|
| Mean | 3,836 |
| Median | 3,839 |
| 95th percentile | 4,698 |
| 99th percentile | 5,295 |
| Maximum | 6,650 |
| Above 8,192 | 0 |

The canonical archive manifest records the full-corpus audit of all 2,384 complete trajectories (1,664 train, 320 development, 400 held-out test): mean 3,836.2 tokens, median 3,839, 95th percentile 4,698, 99th percentile 5,295, maximum 6,650 and zero above 8,192. The longest trajectory leaves 1,542 tokens of headroom. The frozen tokenizer identity matches the manifest. Tokenizer SHA-256:
`f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad`.
The tokenizer must remain frozen.

## Runtime requirement for the 8,192-token profile

The model configuration now exposes a dedicated `reasoning` profile at 8,192 tokens
with the existing target model dimensions. This is an architecture/configuration change,
not a completed training path. The generic V2 trainer currently limits sequence length to 1,024 and does not yet implement full-sequence CUDA mixed-precision reasoning training. The owner has selected Colab NVIDIA T4 as the training environment; local CPU training is no longer the intended training path.

The intended Colab T4 path must use FP16 autocast with gradient scaling and explicitly
preflight a memory-efficient SDPA backend. The T4 is compute capability 7.5; the standard
FlashAttention-2 CUDA implementation targets Ampere-class GPUs and is not the correct
assumption for T4. Do not allow an 8,192-token run to silently fall back to the quadratic
math attention backend. The T4 preflight and complete-context forward/backward test are implemented in `src/mentra/training/reasoning.py`; they must pass on the actual Colab T4 before any Dataset 01 optimizer update. Do not route the full training corpus through the CPU trainer or reduce the 8,192 context to make it fit.

## Training contract

Train on complete ordered trajectories, with the question as context and all six phases
as supervised output. Replay whole trajectories across passes; randomize question order,
never phase order. Use a per-trajectory mean of six phase-level token losses, then average trajectories across each optimizer accumulation group. Record six separate train and development losses. The canonical trainer is `src/mentra/training/reasoning.py`; its Colab launch notebook is `notebooks/train_reasoning_t4.ipynb`.
This is teacher-forced supervised learning, not reinforcement learning.

**Canonical package checksum:** SHA-256 `4119409ff057e12a55f88d17aff9f6f08df030fe5a2744920400e92091b7a3ea` for the locally staged
`mentra_reasoning_dataset.zip`. Verify this checksum before extracting or copying its
contents into this directory. The package is complete and internally hash-verified.

**Repository upload state:** the corpus shards are not yet committed here. The canonical archive remains the single source package until the full shard set can be committed atomically. No partial corpus is represented as canonical. Factual review is still incomplete, and no training run
has started.
