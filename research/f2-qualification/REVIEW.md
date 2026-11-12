# Independent review — F2 (N2) copying development run

**Reviewer:** fresh-context read-only subagent (not the author). **Date:** 2026-11-12. **Branch:** `research/f2-qualification` at `285978f` (implementation) and `c870062` (evidence commit), base `main` `b5a7ac3`.

Method: read-only checks only — no project file was edited, no training was run, nothing was promoted or accepted. Exact commands are quoted in the reviewer's report; headline commands and exit codes are transcribed in `tests.txt`.

## Reviewer findings and how they were handled

| # | finding | severity | handling |
|---|---|---|---|
| F-1 | F2 evidence JSONs were untracked (`?? evidence/…`); not the committed-evidence pattern of F1 | HIGH | Closed: `research/f2-qualification/evidence/{protocol.json, results.json}` committed verbatim, LF-normalized on disk, committed-blob digests re-verified (`bd3f9117…`, `d55c7b94…`) |
| F-2 | Examination-level termination (7-byte budget) reads 1600/1600 everywhere; the `length:5` category-local (6-byte) scoring shows replay-20261133 and noreplay-20261132 at **399/400 (0.9975)** | MODERATE | Verified from raw evidence (`.exam_categories['length:5']`, both arms; both rows were incorrect anyway). **Disclosed** in `REPORT.md` § Caveats. No gate was changed; under a per-category reading the NOT-qualified verdict is identical (both arms also fail the 0.95 accuracy bar / retention). Per-category termination should be preregistered in any reworked attempt |
| F-3 | `run.py` is 462 lines (>400 focused-file guidance) | LOW | Preserved as-is (research tooling; the committed evidence pins `runner_sha256 f1b2fed0…`; splitting would orphan it). `src/` stays under 400 (academy.py 382) |
| F-4 | `answer_tokens_trained` counts tokens presented to the loss (no-update control: 212,316), not applied-update tokens | LOW | Disclosed in `REPORT.md`; recoverable from `optimizer_steps_applied`; F1 evidence had the same semantics |
| F-5 | Dead branch in `test_codes.py` (`… if False else …`) and try/except instead of `pytest.raises` | LOW | Closed: test tidied; 9 passed; ruff clean |
| F-6 | Disclosed deleted 1-step smoke run — no tampering found; `source_sha256` keys use Windows path separators | INFO | Kept as disclosed limitation; splitting/renaming would change digests |

## Reviewer verification that passed unchanged

- Diff vs `main` is exactly: `run.py` (new, research), `academy.py` (+50: **additive optional replay**; the omitted-replay sampling line is byte-identical to `main`), `codes.py` (+26: default-off `exclude`), two test files. No threshold, gate or evaluation edit; no `src/mentra/evaluation/*` change; tests additive only.
- Evidence parses; `results.status == "complete"`; `qualified: false`; `runner_sha256` == committed `run.py`; `contract_sha256` == committed `F2_COPYING.md`; `source_sha256` 32/32 recompute equal; embedded protocol == `protocol.json`.
- Raw-count arithmetic recomputes exactly (every accuracy == correct/total; every category ≥200 items; Wilson 95% intervals recompute; `require_control` fail-closed genuinely applied; global constant control `0.000625` beaten by all trained arms).
- Retention instrument regenerates exactly (`a8ba986b…`); disjoint from the F1 lesson splits and from the 20261115 frozen confirmation; `openings_per_arm == 2`; pre-retention **1.000/1120** for every accepted-parent arm; post-retention replay arms 1.000, no-replay arms 0/1120.
- All 9 checkpoints load with `weights_only=True`; `model_from_checkpoint` + `model_weight_sha256` match the evidence fingerprints; `officially_accepted: false` everywhere; candidate file digests match the evidence.
- The accepted parent (`26dfe6a9…`) and the registry (`cce622e1…`, LF blob) are byte-identical to `main`; F2 was **not** appended to the acceptance registry.
- Cost totals recompute exactly (8400 steps; 1,650,634 answer tokens; 28,800 replay tokens; 229.935 s; 11,267,363 checkpoint bytes).
- No tracked `*.pt`/`*.pth` files; `output/` gitignored; no secrets; the classifier re-executed reproduces all stored diagnosis states.

## Reviewer verdict (quoted)

1. **Evidence sound for recording a negative result?** Substantively yes once the evidence is committed verbatim (done) and the termination caveat is disclosed (done).
2. **Should F2 advance to a separately frozen confirmation?** **No.** 0/3 replay seeds pass (all fail `length:5`: .9325 / .9250 / .8825; seed 31 also `length:6` .9000). The contract's failure policy applies: arms rejected, the accepted F1 parent remains the lineage root, no frozen confirmation may be opened, and a design review is required before any reworked attempt.
3. **Any acceptance/promotion implied?** **No** — verified everywhere (`results.qualified: false`; all 9 checkpoints `officially_accepted: false`; registry lists only F1/CODE-20261112).

## Our concurrence

Each finding was re-checked from the raw evidence before being acted on (F-1 by running `git ls-files`; F-2 by reading `exam_categories['length:5']` for the two arms; F-4 by reading one control record). No evidence file was edited after the run; digests in the report are the committed-blob digests.
