# Model checkpoint and artifact policy

**Academy-specific requirements:** see [binding lesson progression](../product/LEARNING_CONTRACT.md). There is ONE evolving student lineage; after each K0/K1/… lesson, preserve the last **accepted** checkpoint separately from any in-progress candidate. Record parent and child checkpoint checksums, lesson/data/config hashes, previous competency results and next-skill exam. Do not overwrite the accepted checkpoint with a failed update. An explicit optimizer reset between lessons may be audited; resetting student weights silently is never allowed.

**Current limitation:** the existing `--resume-from` command rejects changed datasets and provides **same-corpus recovery only**. Do not call it continual new-lesson training until a distinct verified operation is implemented and evaluated.

- **Live active runs:** `output/` (ignored by Git). `best.pt` selected by validation, `latest.pt` for resumption, JSON report records config/dataset SHA and cost.
- **Storage:** export successful research outputs to an authorized durable private artifact store with their SHA-256 and independent tested restore path. A ZIP containing only new deltas must preserve all dependency lineage.
- **Security:** no pickle-based arbitrary checkpoint loading; `torch.load(weights_only=True)` plus a strict schema and `state_dict`. Only load checkpoints from trusted project sources. Never put API keys, passwords, private data or unlicensed teacher outputs in Git.
- **Legacy weights:** The pre-rebuild Git repository does **not** contain the historical official V0.3 checkpoint. `ARTIFACT_HANDOFF.md` in the fixed archive details the separately provided research ZIPs. Those binary archives have **not been restored, inspected or qualified** by this rebuild. Never invent historical model weights or silently reset them.
- **Model releases:** require independently tested predictions, training data disclosures, reproducible eval config, rights/license review, model card, checksums and rollback. Until then, local checkpoints are **development artifacts**, not a released general-purpose AI.
