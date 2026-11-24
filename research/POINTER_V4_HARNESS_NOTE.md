# Pointer v4 harness note (2026-11-24)

First run crashed before producing results: `bmm` requires matching batch dims; position keys were
`[1,6,256]` while queries were `[32,6,256]`. Fixed by expanding the shared position keys to
`[B,6,256]`. Shape verified (`[32,6,6]`). No numbers from the first run — nothing to preserve.
Corrected run reads `pointer_v4_out/results.json` only.
