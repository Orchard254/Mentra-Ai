# Mentra — confirmed product vision

**Decision date:** 2026-11-12  
**Status:** Owner-confirmed long-term direction. This document defines an ambition, not a claim of existing capability.

## The product

**Mentra is an independently owned, general-purpose AI model with advanced learning and reasoning capabilities.**

Mentra should eventually serve as a useful standalone assistant for natural-language dialogue, writing, question answering, coding, analysis and problem solving. Its model, trained weights, tokenizer, training/evaluation process, and inference runtime must be maintained under the project's control. Existing open-source libraries and ordinary machine-learning techniques are allowed. Using an external model as an optional training teacher is allowed, but shipping an external LLM API wrapper or a scripted FAQ service **does not** count as building Mentra.

## Owner-selected model-building and teaching strategy

Mentra's **student weights start from project-controlled initialization**, not another pretrained LLM checkpoint. Existing open or licensed pretrained LLMs may serve as **optional teachers**: propose lessons, break concepts into validated training examples, diagnose failures, and help choose what to teach next. They are not the released model. The research hypothesis is that this active, relationship-oriented curriculum could help the native student generalize with less verified data than indiscriminate large-scale example collection. This is a **hypothesis**, not a demonstrated shortcut around the need for broad prerequisite language knowledge or high-quality grounded data. See [adaptive curriculum strategy](ADAPTIVE_CURRICULUM_STRATEGY.md).

## Two complementary development tracks

### Track A — Deliver a capable general-purpose model

1. **Executable foundation:** reproducible original model, locally runnable inference, versioned checkpoints, training configuration and integrity tests.
2. **Useful language competency:** acquire legitimate text datasets and evaluate coherent responses, reading comprehension, instruction following, multi-turn conversation and factual uncertainty. Move beyond hand-written micro-grammar and byte-copying diagnostics. Treat data licensing, safety, privacy, hardware, storage and training cost as actual engineering constraints.
3. **Reasoning and coding:** evaluate unseen tasks requiring logical consistency, multi-step reasoning, program synthesis/execution-based evaluation and honest abstention. Compare to existing small open models so we know whether our design is competitive.
4. **Release:** reproducible model card, checkpoint license/data disclosure, standardized independent evaluations, CLI/API inference and a usable application layer. No release claim without actual independently tested model weights.

### Track B — Develop advanced continual learning inside Mentra

1. Preserve already qualified skills while acquiring subsequent tasks using no labeled old-data rehearsal.
2. Reuse earlier neural features **only when** they help; use selective routing and bounded additional parameter memory when transfer is negative.
3. Demonstrate forward transfer with fair old-plus-new portfolios against both scratch and separate-model controls. Count new labels, all optimizer steps, compute, wall time and extra storage.
4. Confirm real generalization on previously unseen inputs, structures and rules with independent sealed splits. Five consecutive new skills across at least two distinct rule families remain an **intermediate research gate**, not the finished general-purpose product.

## Engineering priorities

- **First:** Reproducibly train and release an honest, small, useful text model from the native architecture with a reliable inference interface. Track real-world usefulness separately from synthetic-rule performance.
- **In parallel:** Maintain the strict disjoint-input native adapter architecture and test selective neural reuse on related and unrelated tasks; do not claim it is lifelong intelligence because previous weights are frozen.
- **Later:** Scale data/model/hardware only when measured results justify it, and expand deployment to a user-facing assistant.
- Maintain both scorecards: **product capability** (actual usefulness/accuracy/latency/cost) and **research transfer** (retention, new skill mastery, acquisition cost and generalization). Neither substitutes for the other.

## Boundaries and current state

The original native Transformer and modular adapters exist. The historical official V0.3 student is a narrow controlled-grammar model; its original binary checkpoints are not distributed in GitHub. Development-only actor/recipient experiments show occasional positive transfer, not independent confirmation of five-skill lifelong learning. No modern general-purpose Mentra checkpoint has been independently qualified or released.

Do not infer achievement of AGI, human-level reasoning, zero-forgetting or general-purpose competency from toy or controlled grammar benchmarks. Preserve negative results and research branch history. See [current state](../PROJECT_STATUS.md) and [native runtime](../CONTINUAL_RUNTIME.md).
