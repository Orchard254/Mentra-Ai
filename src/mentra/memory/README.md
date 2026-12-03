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
python scripts/continual_memory_experiment.py --checkpoint "PATH_TO_ACCEPTED_CHECKPOINT.pt" --documents "PATH_TO_PRIOR_AND_NEW_TRAIN.jsonl" "PATH_TO_PRIOR_AND_NEW_DEVELOPMENT.jsonl" --new-stage stories --retention-stages letters --output output/memory-experiment-01 --steps 100 --batch-size 1
```

Supply one or more rights-checked V2 JSONL files. Together they must contain independent train and development records, valid provenance, family separation and stage labels. The runner combines and revalidates them. Prior-skill train/development rows are included only when their exact IDs and hashes appear in the base checkpoint receipts; the new stage must be unexposed, its train rows must be new, and its development rows must not appear in the checkpoint history. Do not point this experiment at sealed examination data.

The report and candidate sidecars are written beneath the new output directory. Compare new-stage loss change and each retention loss change; lower is not always better for both, so inspect absolute before/after losses and perplexities too. The runner does not claim mastery from next-token loss.

## Verification requirements

- tests/unit/test_memory.py verifies exact identity initialization, frozen-base isolation, adapter-only updates and sidecar binding.
- Run the focused test and the full local suite before relying on the implementation.
- Compare all four conditions from the same base checkpoint, tokenizer, corpus, seed and token budget.
- This first experiment tests stable/adaptive parameter separation only. It does not implement autonomous identity discovery, relational consolidation, reliability estimation or task-free routing.
- Replay remains a serious baseline; the adapter must demonstrate a useful advantage on held-out Mentra language skills before it is considered for integration.

## Evidence-derived statistical guardrails

The co-primary transfer/composition family is separate from two non-inferiority guardrails. Retention is the per-seed difference between conditions in prior-skill loss change (after minus before); acquisition is the corresponding difference in new-skill loss change. For both, stable-adaptive minus shared-small is used, so negative values favour the candidate. Both guardrails use the same five seed IDs as the primary family. The fixed non-inferiority margin is +0.02 loss units. Simultaneous Bonferroni two-sided normal-approximation intervals control family-wise coverage across the two guardrails. The classifier accepts neither pass booleans nor caller-supplied intervals; it recomputes the intervals from seed-keyed differences. A guardrail is established as worse only when its lower bound exceeds the margin; otherwise a non-passing result remains inconclusive.
