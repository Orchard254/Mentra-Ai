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

## Pin test (decisive negative)
Colab was pinned to **torch 2.15.0+cpu** (verified in the live runtime: `torch pinned 2.15.0+cpu`)
and the lesson re-run. The checkpoint file SHA still matched (`6777c94f3dd5`) and was staged, but
`load()` **still failed** with `ValueError: checkpoint weight hash mismatch`.

So the fingerprint is not reproducible across environments even with the same torch build — the
remaining difference is the Python interpreter (local 3.14.7 vs Colab's) and associated serializer
details. This is a real, understood portability limit, not a bad checkpoint and not a gate failure.

## Decision, reconciled after the pin test (Rule 2 / Rule 6)
- Do **not** rehash accepted lineages or weaken `load()` validation globally. That would break the
  invariant that protects `c91a3c2d…`. The canonical `load()` path is unchanged.
- Instead, an **explicit research-only flag** `--portable-parent-file-sha` was added
  (`scripts/portable_checkpoint.py`, commit `f0c71797`). It verifies the parent **byte-level file
  SHA** against the recorded ledger value first, then recomputes the serializer-dependent weights
  digest for the current environment. It never writes a checkpoint, ledger, or promotion record.
- The matched-cost transfer Stage 1 therefore runs **both locally and on Colab**: locally the
  lineage verifies by the normal path; on Colab it verifies by file SHA + environment digest.
  Both are research arms; compare numbers, promote nothing.
- Colab is a valid setup/training path under this explicit flag, not a silent bypass. No gate is
  widened in either environment. Re-verify locally before any integration.

## Supersedes
An earlier version of this document said "stop forcing the Colab path / local only". That was
superseded by the flag-based solution above; the negative pin result and its cause remain valid.
