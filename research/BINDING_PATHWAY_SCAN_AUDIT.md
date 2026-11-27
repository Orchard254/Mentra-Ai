# Pre-run audit of the binding pathway scan — findings and resolutions (2026-11-27)

Read-only corrections only. The full pathway scan was **not** run; an already-started run was
stopped and its partial output removed. Accepted `c91a3c2d…` and all gates are unchanged.

| Finding | Resolution |
|---|---|
| Coarse `category_b`/`category_c` roles did not distinguish repeated mentions | Replaced with `category_b_introduction`, `category_b_relation_subject`, `category_c_relation_object`, `category_c_third_fact_subject`; the old roles are retired, not silently redefined. Preregistration Amendment 1 records them. |
| Spans computed on passage alone while generation uses the full prompt with `\n` | `role_span()` now computes every span against the exact full prompt passed to `_generate()`, with BOS offsets and byte-overlap token mapping. |
| Strict decoded equality could drop merged subject spans | `overlap_span()` maps the target's byte offsets to overlapping token indices; tests assert decodes contain the target under real ByteBPE merges. |
| Sham/unrelated controls had no minimum denominator and full counters were discarded | Both now require ≥40 baseline-correct pairs; full counters and denominators are stored in the result; `classify()` rejects undersized controls. |
| Checkpoint/training provenance was not pinned | Pinned `c91a3c2d…` weights hash; verify ledger weights, checkpoint file SHA, loaded weights SHA and row receipt SHAs; abort on any mismatch. |
| Result path overwrote prior evidence | Unique timestamp+UUID run directory and atomic write via `os.replace`; no overwrite path. |
| Repeated baseline generations and redundant sham donor capture | Baselines cached per recipient prompt; sham captures only the recipient's own activation; flushed progress and a preflight estimate added. |
| Pair construction was not asserted | Requires ≥60 receipt-verified pairs, identical passages, correct donor/recipient answers, `qa == a`, donor query = true superfamily, recipient query different; unrelated donor must be a different passage. |
| Tests were too thin | Expanded to 9 focused tests covering roles, full-prompt spans, merges, BOS/final positions, occurrence ordering, control denominators, malformed outputs, alignment skips, baseline caching, immutable writes and checkpoint mismatch. |

## Verification actually executed

- `python -m pytest -q tests/unit/test_binding_pathway_scan.py` → **9 passed**
- `python -m pytest -q` → **374 passed**
- `python -m py_compile scripts/binding_pathway_scan.py` → exit `0`
- Accepted checkpoint file SHA re-verified against the ledger; weights `c91a3c2d…`.

No full scan was started after these corrections; owner authorization is still required.
