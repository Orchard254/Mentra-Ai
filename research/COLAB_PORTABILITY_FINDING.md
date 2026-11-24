# Colab portability finding (2026-11-25, verified)

The Colab notebook setup now works end-to-end for code/data staging, but a **real** portability
blocker was found for any accepted-lineage lesson run there.

## Evidence (from the live Colab runtime)
- GitHub-direct clone with `GH_TOKEN` works: `repo ready /content/Mentra-Ai/Mentra-Ai`.
- The 2 MB gitignored-data bundle stages correctly (`bundle extracted`).
- The uploaded category checkpoint was located in Drive and **file SHA matched**
  `6777c94f3dd5...` — so the upload is intact.
- `load(PRIOR_CP)` then failed: `ValueError: checkpoint weight hash mismatch`.

## Cause (Rule 6 — understood, not a machine limit)
`mentra.artifacts.language.weights_digest()` hashes the **bytes of `torch.save()`**:
`torch.save({k: v.detach().cpu() ...}, BytesIO)` → SHA-256.
- local runtime: Python 3.14.7, **torch 2.15.0+cpu**
- Colab runtime: **torch 2.14.1+cpu**

The byte stream of `torch.save` is version-dependent, so a byte-identical checkpoint produces a
different weights digest on Colab. The accepted lineage (including `5093732c…`) therefore cannot
be verified with the unmodified source on Colab. This is a genuine environment mismatch, not a
bad checkpoint and not a gate failure.

## Decision
- Do **not** rehash accepted lineages or weaken `load()` validation to make Colab work. That would
  break the invariant that protects `c91a3c2d…`.
- Try pinning Colab to torch 2.15.0+cpu (matching local) as a bounded, reversible fix. If the
  digest then matches, Colab runs are valid under the same gates; if not, the matched-cost transfer
  test runs locally (where the lineage verifies).
- No promotion from either environment. Gates unchanged.
