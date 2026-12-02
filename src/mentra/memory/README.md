# memory subsystem

**Status:** experimental implementation; not part of the accepted student path.

**Responsibility:** Investigate cross-lesson retention and adaptation without changing the accepted V2 Transformer weights. The first mechanism is a frozen accepted base plus a small trainable residual adapter. The adapter is stored as a separately fingerprinted sidecar and can only be loaded with the exact base checkpoint and tokenizer.

## Mechanism and boundaries

- The accepted base model is frozen and remains byte-for-byte unchanged during adapter training.
- A zero-initialized bottleneck residual starts as an exact identity mapping, preserving the base model's initial logits.
- The adapter learns new lesson behavior through the base model's existing hidden representation and tied output head.
- The local experiment compares shared fine-tuning, shared fine-tuning with 15% prior-skill replay, stable/adaptive adapter training, and adapter training with replay.
- New-skill and prior-skill development splits are evaluated before and after training. Sealed exams are never opened by this runner.
- Every candidate is research-only. No ledger write, accepted checkpoint promotion, or automatic integration occurs.

## Local experiment

Install the project in editable mode, then run from the repository root:

```powershell
python scripts/continual_memory_experiment.py --checkpoint "PATH_TO_ACCEPTED_CHECKPOINT.pt" --documents "PATH_TO_VALIDATED_V2_DOCUMENTS.jsonl" --new-stage sentences --retention-stages letters --output output/memory-experiment-01 --steps 100 --batch-size 1
```

The documents file must be a single rights-checked V2 JSONL corpus with independent train and development records, valid provenance, family separation and stage labels. Do not point this experiment at sealed examination data. Choose a new stage and retention stages actually represented in the base checkpoint's recorded exposure.

The report and candidate sidecars are written beneath the new output directory. Compare new-stage loss change and each retention loss change; lower is not always better for both, so inspect absolute before/after losses and perplexities too. The runner does not claim mastery from next-token loss.

## Verification requirements

- tests/unit/test_memory.py verifies exact identity initialization, frozen-base isolation, adapter-only updates and sidecar binding.
- Run the focused test and the full local suite before relying on the implementation.
- Compare all four conditions from the same base checkpoint, tokenizer, corpus, seed and token budget.
- This first experiment tests stable/adaptive parameter separation only. It does not implement autonomous identity discovery, relational consolidation, reliability estimation or task-free routing.
- Replay remains a serious baseline; the adapter must demonstrate a useful advantage on held-out Mentra language skills before it is considered for integration.
