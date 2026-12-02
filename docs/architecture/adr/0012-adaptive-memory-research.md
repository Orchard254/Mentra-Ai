# ADR 0012 — Frozen-base adaptive memory research mechanism

**Status:** Accepted for isolated research implementation only (owner-directed, 2026-12-03).
**Scope:** Reserved memory subsystem; no accepted-student integration or checkpoint promotion.

## Context

Mentra's active native language model is a fixed-shape V2 Transformer with a strict checkpoint and tokenizer contract. Its accepted student must remain the same evolving lineage, and historical weights must not be silently replaced. Continual-learning research has identified stable/adaptive memory separation as promising, while the supplied Experiment 66 report found a dual-memory model better than a capacity-matched shared model but worse than historical replay. The result is preliminary and comes from a separate synthetic task environment.

The memory subsystem was reserved for measured retention, transfer and safe integration. A first experiment must therefore be reversible, CPU-trainable, sidecar-based and compared against strong shared-learning and replay controls.

## Decision

1. Expose the existing V2 model's normalized contextual hidden states through a method that adds no parameters and does not alter state-dict keys or checkpoint shape.
2. Implement an experimental adaptive-memory wrapper: freeze the accepted base model and train a small bottleneck residual adapter over its hidden states, reusing the existing frozen output head.
3. Zero-initialize the adapter's up-projection so the wrapped model initially produces exactly the same logits as the base model.
4. Save the adapter as a separately fingerprinted sidecar bound to the exact base checkpoint, base weights and tokenizer. Never modify the accepted checkpoint or acceptance ledger.
5. Compare four conditions from identical base weights and data: shared fine-tuning; shared fine-tuning with 15% historical replay; frozen-base adaptive adapter; frozen-base adaptive adapter with 15% replay.
6. Evaluate the new lesson and each prior skill on public development data before and after training. The experiment runner must not read sealed exams or make promotion decisions.
7. Keep the mechanism experimental until it demonstrates repeatable improvements over the existing learning path and replay under the same data, seed, compute and retention gates.

## Why this is the first mechanism

The frozen base directly protects the existing representation from parameter interference. The small adapter provides a bounded path for new learning without changing the base model. Replay remains in the comparison because Experiment 66 reported stronger retention and new-task accuracy for replay than for dual memory.

This design is deliberately narrower than the full research proposal. It does not claim autonomous stable-knowledge discovery, identity alignment, relational consolidation, source-reliability estimation, or task-free routing. It tests whether a protected representation plus a trainable residual is useful for Mentra's actual language lessons.

## Consequences and risks

- The adapter has far fewer trainable parameters than full fine-tuning; the comparison is not parameter-capacity matched. Report trainable parameter counts and compute costs, and do not attribute gains solely to memory separation.
- A frozen base may not contain features needed by a new lesson. The adapter may underfit or fail to transfer.
- The residual can still alter predictions on old skills, so freezing the base does not guarantee zero behavioral forgetting.
- Replay may outperform the adapter. A negative result is valid and should stop or redirect this mechanism.
- Candidate sidecars are not accepted checkpoints and require the exact base checkpoint and tokenizer to load.
- No changes are made to the tokenizer, model dimensions, accepted weights, optimizer lineage, curriculum ledger or default training path.

## Verification

- Focused tests check exact identity initialization, base-weight immutability, adapter-only updates and sidecar fingerprint binding.
- Run the full local test suite before local training.
- Run all four conditions with the same base checkpoint, corpus, seed and token budget; preserve raw reports and candidate hashes.
- Acceptance requires held-out new-skill improvement without unacceptable prior-skill regression across multiple seeds. Next-token loss alone does not establish language mastery.
