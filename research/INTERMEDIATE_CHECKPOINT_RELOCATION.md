# Intermediate checkpoint relocation (2026-11-25)

User asked to clear space on C:. Twenty **intermediate** step checkpoints from research-only run
directories were **moved, not deleted**, to:

`D:\Mentra-IntermediateCheckpoints\` (relative `output/...` paths preserved; `manifest.json` records
every moved file and total bytes = 1,144,000,000 approx).

## What was moved
Only `*.pt` files with names other than `step-00002800.pt` from:
`output/novel-label-composition`, `output/fresh-label-composition`, `output/transfer-control`,
`output/transfer-threehop`, `output/transfer-stage1`.

## What was NOT touched
- All final checkpoints (`step-00002800.pt`) and all `eval_results.json` / `run.json` evidence.
- `output/academy/ledger/`, the accepted `c91a3c2d…` checkpoint, older accepted-lineage checkpoints,
  `readout.pt`, and the active `output/complete-recipe-composition` run directory.
- Trained binaries remain out of Git; nothing in this move alters the ledger or any gate.

C: free space went from 5.22 GB to 6.29 GB. If more space is needed, the next safe step would be a
further move of intermediate snapshots from other research dirs, preserving all finals and ledgers.
