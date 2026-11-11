# Optional native causal skill adapters

The original `MentraLM` core can now learn an **optional** causal, low-rank attention correction inside each new neural skill adapter. The source Transformer and existing skill adapters remain frozen. This is a method for acquiring neural skill capabilities, not a memory/RAG/teacher interface.

To enable the new mechanism on a **new** modular learner (requires a real local native source checkpoint):

```bash
python -m mentra.continual train --base checkpoints/source.pt \
  --manifest skills/actor.json --checkpoint checkpoints/actor_attn.pt \
  --report reports/actor_attn.json --attention-rank 8 \
  --readout-rank 32 --rank 8 --steps 700 --batch-size 16
```

The checkpoint is saved only if the new skill passes >=95% (CLI default) free-generation validation at two consecutive checks; otherwise training records a refusal. For the 90% **exploratory** gate used in the existing native benchmark, the original benchmark passes `mastery_threshold=.90` directly to the Python training function. The CLI does not silently lower production qualification thresholds.

When continuing an already qualified checkpoint:

```bash
python -m mentra.continual train --resume checkpoints/actor_attn.pt \
  --manifest skills/recipient.json --checkpoint checkpoints/recipient_attn.pt \
  --report reports/recipient_attn.json --rank 8 --steps 700 --batch-size 16
```

The saved attention rank is inherited on resume. To reject an accidental architecture change, explicitly supply a mismatched `--attention-rank` and observe `ARCHITECTURE_MISMATCH_RESUME`.

Existing schema v1/v2 checkpoints are restored without attention adapters and retain identical predictions. No saved official V0.3 weights are supplied in this repository; the scripts cannot fabricate a trained student. The research report is `docs/research/CAUSAL_ATTENTION_NATIVE_DEVELOPMENT_2026-11-12.md`. Its two-seed recipient results are mixed, so **no transfer benefit or final AI product is claimed**.
