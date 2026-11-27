# Auxiliary binding implementation verification (local, 2026-11-26)

This records local execution evidence only. It is not a training result, learning claim,
or promotion.

## Commands

```powershell
python -m py_compile scripts/auxiliary_binding_trainer.py scripts/evaluate_auxiliary_candidates.py scripts/run_auxiliary_3seed.py scripts/run_auxiliary_3seed_child.py scripts/run_auxiliary_control_3seed.py scripts/run_auxiliary_control_3seed_child.py tests/unit/test_auxiliary_binding.py
python -m pytest -q tests/unit/test_auxiliary_binding.py tests/unit/test_documents.py
python scripts/run_auxiliary_smoke.py
```

## Results

- `py_compile`: exit `0`.
- `pytest`: `21 passed`.
- Smoke:
  - `correct training=True aux_windows=16 finite=True changed=True`
  - `random training=True aux_windows=16 finite=True changed=True`
  - `accepted_sha 9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`
  - `expected_sha 9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`
  - `accepted_sha_unchanged True`
- Fingerprint write/verify succeeded in separate processes for both arms.

No hosted CI job is claimed. The accepted checkpoint remains frozen.

## Corrections after review of `4f75f919` (2026-11-26)

Two audit gaps from the review were closed in `scripts/evaluate_auxiliary_candidates.py`,
`tests/unit/test_auxiliary_binding.py` and `research/ACCEPTED_SKILL_INVENTORY.json`:

1. Accepted skills are now derived from the **accepted ledger decision chain**, not keyword
   matches in `V2_LEARNING_REPORT.md` / `V2_RESEARCH_STATUS.md`. Each of the nine pre-registered
   skills (`AUXILIARY_BINDING_OBJECTIVE_PLAN.md`, lines 54-58) declares a `lesson_id` anchor in the
   inventory; `accepted_lineage()` walks `accepted.json` back through `previous_decision_digest`,
   verifying each node's status, digest/filename agreement and parent-checkpoint link. The evaluator
   fails closed if an inventoried skill is omitted, if its lesson is absent from the accepted chain,
   or if exams are not in one-to-one correspondence with the nine skills.
2. `verify_arm_provenance()` now also compares `trainer_sha256`, `tokenizer_sha256` and `optimizer`
   across the correct and random-label arms, in addition to the older fields. Tests reject a
   mismatch in each of those fields.

**Correction to the review wording:** "every accepted lesson has exactly one retention exam"
cannot hold — the verified chain contains 25 accepted lessons, and the current accepted node has
three exams (`broken_chain`, `held_template`, `sealed_threehop`). The implemented requirement is the
pre-registered one: each of the nine inventoried skills is anchored to an accepted lesson and maps
to exactly one retention exam. This is checked directly, not inferred from document wording.

### Commands

```powershell
python -m py_compile scripts/evaluate_auxiliary_candidates.py scripts/auxiliary_binding_trainer.py scripts/run_auxiliary_3seed.py scripts/run_auxiliary_control_3seed.py tests/unit/test_auxiliary_binding.py
python -m pytest -q tests/unit/test_auxiliary_binding.py tests/unit/test_documents.py
python -m pytest -q
python scripts/run_auxiliary_smoke.py
python -c "import sys; sys.path.insert(0,'scripts'); import evaluate_auxiliary_candidates as ev; print(ev.accepted_lineage(), ev.derive_accepted_skills(), ev.expected_prior_exams())"
```

### Results (actually executed locally)

- `py_compile`: exit `0`.
- Focused `pytest`: **23 passed** (was 21; two new provenance/inventory tests).
- Full local suite: **340 passed** in 172.73 s. No hosted CI run is claimed.
- Smoke: `correct training=True aux_windows=16 finite=True changed=True`;
  `random training=True aux_windows=16 finite=True changed=True`;
  `accepted_sha 9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`, unchanged.
- Ledger derivation: 25 verified acceptance nodes; derived skills and expected exams are both the
  nine pre-registered names; actual `build_prior_exams()` keys match exactly.
- Known historical gap: the root initialization decision `1afff5fdda955c26ea2121e609adfaedbb1dc4fb8bdb0a1781fa76e4a3e91945`
  referenced by `V2/KICD/K0/PP1` is absent from every ledger directory. The chain is verified from
  `V2/KICD/K0/PP1` to `accepted.json`; all nine skill lessons are inside that verified suffix. This
  is **not** a claim of a complete root-to-head chain.

No three-seed experiment was run and no promotion occurred. The accepted `c91a3c2d…` student stays frozen.

## Head-decision integrity check (2026-11-26, follow-up to `09b62f6a`)

The remaining issue from the `09b62f6a` review is closed: `accepted_lineage()` now loads
`decision-<digest>.json` and requires it to equal `accepted.json` exactly, instead of only checking
that the file exists. Parent records already had digest/filename and parent-link checks; the head now
has the same strength of validation. The real ledger passes this check
(`accepted.json` == `decision-d5af9b17…json`).

Regression coverage:
- the real head is compared to its decision record;
- a temp ledger with a tampered `accepted.json` weights field is rejected
  (`test_accepted_head_must_match_its_decision_record`).

PR #171 is a separate workstream and was not touched. It remains unmerged: stale base, older
training architecture, `91d6e51c…` weights instead of the protected `c91a3c2d…`, missing `wheel`
CI dependency, and no actual CUDA/Drive evidence. No promotion or gate change is made here.

## Clean-checkout ledger fixture (2026-11-26, follow-up to `3a20247d`)

`output/` and `*.pt` are gitignored by policy, so a bare checkout has no accepted ledger or
checkpoint. The ledger-lineage tests now generate a deterministic, non-sensitive decision chain in
test setup (`ledger_fixture` in `tests/unit/test_auxiliary_binding.py`) covering the eight accepted
lessons that anchor the nine pre-registered skills. `expected_prior_exams()` resolves the ledger
source through `LEDGER` so it is consistent with a fixture or the real ledger. Weight-dependent
tests skip with an explicit reason when the protected checkpoint is absent; no binary or fake
student is committed.

Evidence from a detached clean worktree at `3a20247d` with the updated test/evaluator files:
- focused: **17 passed, 7 skipped** (skips are the weight-dependent tests, reason printed);
- full suite: **333 passed, 7 skipped, 1 failed**. The single failure is
  `test_runtime_imports_resolve_inside_this_checkout`: a locally installed editable `mentra`
  resolves to `C:\PROJECT\Mentra-Ai\src\mentra` instead of the worktree. That is an environment
  artifact of running a worktree on a machine with the package installed, not a repository defect.
- Isolated clean environment (same detached worktree with
  `PYTHONPATH=<worktree>/src`, so imports do not resolve to an editable install): full suite
  **334 passed, 7 skipped, 0 failed** in 159.62 s. The previously reported import failure is
  therefore confirmed as interpreter contamination, not a repository defect.
- Main working tree with the protected artifacts present: focused **24 passed**, full suite
  **341 passed**.

The repo policy (`docs/operations/CHECKPOINTS.md`) requires successful research outputs to live in
an authorized private artifact store with a tested restore path. A truly clean full suite therefore
needs that restore step; the path/credentials are not available in this checkout.

## Harness defect found during the first 3-seed run (2026-11-26)

The first correct-arm run failed closed on seeds `314159` and `271831`: child
`verify_fingerprint()` rejected `entry['sha256']`. Cause: `novel_label_lesson._fresh_id` used a
module-global counter, so `build_training_records()` returned different record IDs depending on how
many rows had been generated earlier in the same process. The parent process built all three seeds;
each child built only its own, so only the first seed matched. This is a harness defect, not a
learning result — no candidate from that run is admissible.

Fix: `novel_label_lesson.reset_fresh_id()` is called at the start of `build_training_records()`,
making the function a pure function of `(parent_state, seed)`. Regression test:
`test_training_records_are_independent_of_call_order`.

Verification after fix:
- record SHA for each seed is identical before and after an intervening call to another seed
  (`27182=1c509f55…`, `314159=07663716…`, `271831=955c02b2…`);
- write fingerprint in one process, then `verify_fingerprint(seed)` in three **separate** processes:
  all three report OK (this cross-process check should have preceded the long run);
- focused pytest: 25 passed.

No candidate weights, gates, thresholds or the accepted student were changed. The invalid run's
outputs were discarded and both arms were relaunched from the corrected fingerprint.

## Activation-probe performance stall (2026-11-27)

The first full probe attempt consumed ~20,000 CPU-seconds over 5 h 39 m with no result file.
It was not hung: the CPU was continuously busy. Benchmarking identified the cause —
`query_span()` searched backwards over token slices and decoded a fresh slice at each step,
making it O(n²). Measured: 100 calls took 11.7 s, projecting ~11 hours for the 336k calls
needed to filter 168,792 candidate cases before measurement even began.

Fix (no change to thresholds, gates, controls or the 600-case panel):
- `query_span()` now maps the query subject's UTF-8 byte offsets to token positions in one
  pass using cached token byte lengths; a test asserts it matches the old brute-force
  implementation on real-tokenizer passages.
- Encodings are cached across layers/control modes (`encode_cached`), and case filtering
  stops as soon as the preregistered 600 aligned cases are collected.
- Measured after fix: 600-case filtering 424 s; 24,000 generations projected at ~12 min
  (0.03 s each). Expected total ~20 min instead of >11 h.

The stalled run was stopped and none of its output was used. `c91a3c2d…` remained unchanged.

### First completed probe attempt — instrument defect, discarded

After the speed fix, the probe completed but returned 600/600 `malformed_base` answers and an
`INCONCLUSIVE / insufficient_valid_pairs` verdict. Cause: prompts were built as
`... group?` without the training record's trailing newline, so the model emitted an empty
continuation (`_generate` returned `''`); the parser correctly marked it malformed. Verified directly:
`... group?` → `''`, `... group?\n` → `'yes.'`. All prompts now end with `\n`, matching `detailed_exam`.
A subsequent zero-valid entity control was traced to `entity_span()`'s decode-based search failing on
merged tokens; it now uses the same linear byte-offset mapping as `query_span`. Both defects are
covered by tests. The malformed run's output was discarded; no learning claim was made from it.
