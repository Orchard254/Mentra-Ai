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

The full-corpus audit verified all 2,384 complete trajectories (1,664 train, 320 development, 400 held-out test) using the frozen tokenizer. The longest trajectory leaves 1,416 tokens of headroom. Tokenizer SHA-256:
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
math attention backend. The actual T4 forward/backward backend test remains outstanding. Do not route the full training corpus through the CPU trainer or reduce the 8,192 context to make it fit.

## Training contract

Train on complete ordered trajectories, with the question as context and all six phases
as supervised output. Replay whole trajectories across passes; randomize question order,
never phase order. Balance loss by phase and record six separate development losses.
This is teacher-forced supervised learning, not reinforcement learning.

**Canonical package checksum:** SHA-256 `b39e108b9d53ee1b365a35949bead2dbe0b35ccf5413137be622bde3ab450d36` for the locally staged
`mentra_reasoning_dataset.zip`. Verify this checksum before extracting or copying its
contents into this directory. The package is complete and internally hash-verified.

**Repository upload state:** corpus files are not yet committed here. The Library file
transfer service rejected further uploads due to its daily limit, so no partial corpus is
being represented as canonical. Factual review is still incomplete, and no training run
has started.
