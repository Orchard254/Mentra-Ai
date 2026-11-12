# ADR-0002 — Original model, explicit splits and versioned resumable training

**Status:** accepted, 2026-11-12

The first maintained model is the original MentraLM Transformer, moved without changing source bytes. The tokenizer is the original UTF-8 byte tokenizer. Its limitations are acknowledged; architecture and tokenizer upgrades need reproducible baselines, tests and ADRs.

- Save native **model + optimizer + completed step + CPU/CUDA RNG + dataset hashes + configuration** under schema `mentra-native-v1` with atomic replace.
- Never claim checkpoint compatibility with historical V0.3 files just because both use `torch.save`; the old package format is different. Use an explicit, audited migration tool if and when those trusted weights become available.
- Training uses explicitly chosen train and validation files. Exact shared lines are rejected; future large-corpus pipelines require substantially stronger contamination checks.
- Resume fails closed on different data bytes, model dimensions or optimization protocol. CPU same-version deterministic replay has a regression test; no cross-GPU reproducibility guarantee.
- Evaluation on a new held-out split is separate from training and must not tune the model. Record all test queries and checksum paths.
- The model is small and unconstrained at initial state; a functioning CLI or decreasing byte-level loss must not be called intelligence.

We will benchmark tokenizer improvements, dataset quality and conceptual teaching only after the basic product training/recovery loop is stable.
