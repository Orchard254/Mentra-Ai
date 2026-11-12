# Maintained system architecture

```text
                         AI agent work queue / reviews
                        (agents/tasks, AGENTS.md, CI)
                                      |
   verified source data --- [datasets] --> [native model train] --> [checkpoint]
          |                              |                         |     |
    independent splits             eval/validation               |     +--> model inference CLI
          |                              |                         |
   future licensed teacher -> audited curricula / experiments -> recorded evidence

     research/INDEX.md -------------------------> fixed historical archive revision
```

### Current implemented path (Phase 0)

- `model.py` is the byte-for-byte original causal `MentraLM` Transformer. It has a tied embedding/output projection and causal attention.
- `tokenizer.py` is the original byte-level UTF-8 tokenizer (not a mature language tokenizer).
- `datasets.py` requires explicit, separate train/validation files and rejects exact shared lines and identical split bytes. **This is not a semantic deduplication system.**
- `train.py` runs real PyTorch training, fixed-window validation, checkpointing and same-protocol resume; training does not inspect a final test split.
- `checkpoints.py` writes weights and optimizer/RNG state atomically, adds a versioned schema, and uses safe PyTorch checkpoint loading.
- `inference.py` executes locally on saved Mentra weights with no teacher or network.
- `cli.py` exposes one product-facing command `mentra doctor|train|generate|inspect|evaluate`.

### Planned bounded domains (not implemented yet)

- `curricula/`: concept graph, prerequisite diagnosis and provenance-checked lesson sequences.
- `teachers/`: **optional**, licensed local/remote teacher adapters with token/cost audit; never a production inference requirement.
- `evaluations/`: standardized, independent, leakage-audited suites for language, reasoning, math and coding.
- `memory/`: experimentally validated selective neural feature reuse, without assuming frozen adapters alone solve general lifelong learning.
- `services/`: versioned inference API only after the standalone model has real capability and security checks.

Do not create empty directories or packages merely to simulate progress. Add each domain when its first tested implementation exists. See `adr/` for engineering decisions.
