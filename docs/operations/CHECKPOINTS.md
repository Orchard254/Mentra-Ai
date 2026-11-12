# Model checkpoint and artifact policy

- **Live active runs:** `output/` (ignored by Git). `best.pt` selected by validation, `latest.pt` for resumption, JSON report records config/dataset SHA and cost.
- **Storage:** export successful research outputs to an authorized durable private artifact store with their SHA-256 and independent tested restore path. A ZIP containing only new deltas must preserve all dependency lineage.
- **Security:** no pickle-based arbitrary checkpoint loading; `torch.load(weights_only=True)` plus a strict schema and `state_dict`. Only load checkpoints from trusted project sources. Never put API keys, passwords, private data or unlicensed teacher outputs in Git.
- **Legacy weights:** The pre-rebuild Git repository does **not** contain the historical official V0.3 checkpoint. `ARTIFACT_HANDOFF.md` in the fixed archive details the separately provided research ZIPs. Those binary archives have **not been restored, inspected or qualified** by this rebuild. Never invent historical model weights or silently reset them.
- **Model releases:** require independently tested predictions, training data disclosures, reproducible eval config, rights/license review, model card, checksums and rollback. Until then, local checkpoints are **development artifacts**, not a released general-purpose AI.
