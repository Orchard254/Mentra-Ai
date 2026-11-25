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

C: free space went from 5.22 GB to 6.29 GB after the first move; the subsequent 93-minute
complete-recipe run consumed that headroom. After the run finished, its 4 intermediate checkpoints
were also moved (manifest now 24 files, 1,376,887,176 bytes); C: free = 5.33 GB. The final
`step-00002800.pt` and all JSON evidence remain in place. Filesystem verification on 2026-11-25:
archive exists, manifest entries match the 24 moved `.pt` files, final checkpoints for
novel-label / fresh-label / complete-recipe are present. Nothing was deleted.

2026-11-26: 8 more intermediate checkpoints moved from binding-readout, subject-binding,
complete-recipe-composition, complete-recipe-counterbalanced and subject-tether directories
(manifest now 32 files, ~1.84 GB). Adapter artifact `binding.pt` and all finals kept in place.
