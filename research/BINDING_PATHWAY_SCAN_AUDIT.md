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

## Task 2 — causal contrast redesign (2026-11-27, before execution)

| Finding | Resolution |
|---|---|
| Donor and recipient shared the identical passage and subject, differing only in query group, so earlier activations were necessarily identical under causal attention | Pairs now use different subjects and different chains (`a`, `b`, `c` differ), with independently verified opposite answers (`yes` / `no`) and different passages |
| No receipt-verified three-hop pair can share a query superfamily and have opposite answers (all `yes` rows query `animal`; all `no` rows query `artifact`/`plant`) | Recorded as Amendment 2 in the preregistration before execution; query-side roles are answer-side controls, not subject-transfer tests |
| Identical-activation interventions would produce meaningless zero results | `CONTRAST_TOLERANCE = 1e-6` preflight plus per-pair activation comparison; pairs without contrast at a role are skipped and counted; query-side unequal spans are reported unavailable |
| Occurrence matching could select substrings | `overlap_span()` now requires whole-word byte boundaries |
| Relative checkpoint paths could fail outside the repo root | `verify_provenance()` resolves relative paths against `ROOT` |
| Runtime estimate used an unverified constant | Measured five-generation benchmark supplies `seconds_per_generation`; estimate is explicitly derived from that measurement |
| Sham/no-op and unrelated controls needed revisiting | Sham captures only the recipient's own activation; unrelated donor is a `no`-answer row from a genuinely different passage with contrast checked |

Verification actually executed after Task 2:
- `python -m pytest -q tests/unit/test_binding_pathway_scan.py` → **9 passed**
- `python -m pytest -q` → **374 passed**
- `python -m py_compile scripts/binding_pathway_scan.py` → exit `0`
- Receipt-verified contrasting pairs build successfully (5-pair smoke: different subjects/chains, opposite answers, equal passage-role spans).
- Accepted checkpoint SHA re-verified; `c91a3c2d…` unchanged. No full scan executed; no result directory exists.

Owner authorization is still required before the scan may run.

## Task 3 — enforced preflight gate (2026-11-27, before execution)

- `gate_contrast()` is now called before the scan loop; `execute_scan()` cannot reach `measure()`
  until it passes. `MIN_PREFLIGHT_SAMPLES = 3` for required passage roles, `min_abs_diff > 1e-6`.
- Query-side roles remain answer-side controls; they are gated only when they have sufficient samples.
- Gate failure aborts and writes a unique `preflight-gate.json` diagnostic containing the failing
  values and all preflight contrasts. No scientific threshold was changed.
- The `build_pairs()` docstring now matches the implementation exactly: donor and recipient use
  different subjects/chains, both chains lead to superfamily `S` (`animal` in practice), and the
  query groups necessarily differ (`animal` vs `plant`/`artifact`), producing `yes` vs `no`.
  Amendment 2 and this audit state the same relationship; no contradiction remains.

Verification actually executed after Task 3:
- `python -m py_compile scripts/binding_pathway_scan.py` → exit `0`
- `python -m pytest -q tests/unit/test_binding_pathway_scan.py` → **14 passed**: failed contrast
  prevents execution, insufficient samples prevent execution, passing gate permits execution,
  gate-failure diagnostic is written uniquely, and a query-side role with samples but no contrast
  aborts.
- Full local suite: **379 passed**. Checkpoint file SHA matches the ledger and weights are
  `c91a3c2d…`; no modification.
- No full pathway scan was executed; no result directory exists. Owner authorization is required.
