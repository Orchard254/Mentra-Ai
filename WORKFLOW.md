# Mentra — efficient experiment and archive workflow

The repository's training curricula remain the source of truth for each experiment; `mentra.workflow` is a thin, CPU-capable orchestration layer. It **does not change training algorithms or success criteria**.

## Inspect available weights before starting

```bash
python -m mentra.workflow inventory
python -m pytest -q tests/test_workflow.py
```

Restore the trusted baseline archive first if this is a fresh GitHub clone. See [ARTIFACT_HANDOFF.md](ARTIFACT_HANDOFF.md). Official V0.3 must never be overwritten. Verify source hashes before each experiment and use new output paths.

## One command to run and record a controlled experiment

The command below is deliberately a **dry run**, so it produces no training updates:

```bash
python -m mentra.workflow run --experiment contrastive \
  --run-id reproduce-v010-1012 --init-from checkpoints/seed910/mentra-v0.9-diverse.pt \
  --report reports/reproduce_v010_1012.json --output checkpoints/reproduce-v010-1012 \
  --dry-run -- --seed 1012 --dataset-seed 1012 \
  --previous-order-seed 910 --source-dataset-seed 808 \
  --steps 600 --eval-every 200
```

Remove `--dry-run` to rerun this **historical** V0.10 experiment, producing new separate files. **Important:** old V0.10 `contrastive_curriculum` only supports seeds 1010–1013. A new V0.11 experiment must implement and register its own seed-safe split protocol; do not reuse an earlier final-test split for future model selection.

The runner records: SHA-256 of the input checkpoint, exact Python/module command and flags, UTC timestamps, elapsed wall-clock seconds, exit code, log and hashes of newly generated reports/checkpoints. A failed run remains visible with its log and failure status.

## Package *only* the new outputs

```bash
python -m mentra.workflow bundle \
  --base-checkpoint checkpoints/seed1013/mentra-v0.10-contrastive.pt \
  --file checkpoints/new-experiment/new-model.pt \
  --file reports/new-experiment.json \
  --file runs/new-experiment/run.json \
  --file runs/new-experiment/training.log \
  --archive artifacts/new-experiment-delta.zip
python -m mentra.workflow verify artifacts/new-experiment-delta.zip --root .
```

This produces a ZIP with the new files plus `artifact_manifest.json`. The original V0.10 source weight is represented by its *path and SHA-256*, not duplicated. The original hash-verified full-history V0.10 archive is the cold recovery baseline; future verified **incremental** ZIPs refer to it and to their own source checkpoints.

On restoration, **verify both the delta ZIP and the trusted source checkpoint's SHA-256**. A delta alone cannot recreate a missing base checkpoint. Do not delete older Library backups until their recovery paths have been exercised.

## Storage layout and GitHub hygiene

- **GitHub:** source, tests, `WORKFLOW.md`, concise human-readable findings; one milestone branch/PR/merge.
- **Runtime:** `checkpoints/` for weights, `reports/` for machine JSON, `runs/` for execution logs/records, `artifacts/` for incremental ZIPs.
- **ChatGPT Library:** the original full-lineage v0.10 baseline and occasional verified incremental backups. The older v0.9 full backup is retained as insurance.
- **Validation:** test suite for code changes; official model remains V0.3 until separately justified promotion. The wrapper does not certify scientific validity.

No automatic uploading, deleting or GitHub releases: those require an available authorized storage integration. All artifact creation and uploads must be verified before reporting success.
