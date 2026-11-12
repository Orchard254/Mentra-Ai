# Frozen protocol — comparison rebuild from the verified preserved parent

Base: `main` @ `1c139f8` (post #70/#71 merges). Owner: "i dont know… what I
only need is results" → authorization to choose the path. Decision (Option A):
**roll back to the original verified preserved checkpoint and rebuild with
boundary protection for ALL previously trained skills, not only foundations**.

Parent (unchanged, must verify before every load):
`output/imported/same-candidate.pt`
SHA256 `7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6`
weights fingerprint `16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae`.
Lineage head before rebuild: engine →copy_symbol→copy_sequence→symbol→POS1→POS2→POS3→combine→same
(old shortcut-compatible scaffold data). This student ALREADY knows positions;
it never learned position-selective comparison on the corrected contrasts.

Rollback basis: PRs #69 (kept as evidence, but superseded for practice) and
#70 (failed gate) both preserved as artifacts. This rebuild does not "fix up"
either artifact; it starts from the verified original and applies the corrective
allocation from the very first lesson.

## Frozen rules (no tuning after execution begins)

- Stages (one bounded lesson each, stop on first failed gate):
  POS1 → POS2 → POS3 → combine → same. Foundations are NOT retrained.
- Every check measures ALL previously trained lessons (foundations AND
  comparison-path) — the missing protection. Boundary = each lesson's score
  immediately before this rebuild starts (from this run's baseline), kept per
  metric group (accuracy; per-class; all four POS contexts; SAME negative
  cohorts). Pass = new-skill gate per name (engine/copy_symbol 1.0; others
  ≥0.95 per class and per required subgroup/context) AND **every** prior
  lesson's accuracy ≥ boundary accuracy − 0.05 AND, per required metric, every
  once-adequate value ≥ its boundary value − 0.05 (skills at 1.0 boundary keep
  every subgroup ≥ 0.95).
- AdamW .001, batch 32 = 16 balanced new (binary class-balanced) + 16 replay
  slots, CPU 2 threads, optimizer reset at every boundary, seed 20261114
  (data fixed as committed).
- Replay quotas (sum 16; binary-label quotas are even to keep class balance):
  - POS1: engine1 copy_symbol1 copy_sequence2 symbol2 POS2 2 POS3 2 combine 2 same 4
  - POS2: engine1 copy_symbol1 copy_sequence2 symbol2 POS1 4 POS3 2 combine 2 same 2
  - POS3: engine1 copy_symbol1 copy_sequence2 symbol2 POS1 4 POS2 2 combine 2 same 2
  - combine: engine1 copy_symbol1 copy_sequence2 symbol2 POS1 2 POS2 2 POS3 2 same 4
  - same: engine1 copy_symbol1 copy_sequence2 symbol2 POS1 2 POS2 2 POS3 2 combine 2
- Max 1000 steps per stage; public check every 100; weakest-group selection
  with public answer-loss tie-break; early stop at first fully passing check.
- If any stage fails its gate: stop, save the candidate as UNACCEPTED, repeat
  nothing, report honestly; prior candidates preserved; the owner gets the
  failure + last passing parent.
- Continuation comparison (goal's multi-seed evidence): ONLY for POS1 if it
  passes: UNIFORM16 vs the declared POS1 quota, seeds {80,81,82}, matched
  budgets — the same treatment/control comparison used before.
- Costs reported per stage (steps/new/replay/tokens/wall time/hashes).
- Confirmation reservation NEVER opened. No promotion, no acceptance, no
  Academy claims, ever, from this run.

**Execution record (comparison-rebuild/run.py authorized):** POS1 PASSED
under these rules (weakest-group context gate included) — but only at 1 of its
11 evaluation checkpoints (step 500). POS2 reached ≥0.95 on the new skill at
all 11 checkpoints (1.0 at six) and **passed the combined gate at 0 of 11**:
every failure was on a previously trained skill (prior position3
`target_only_negative` 16/16 → 15/16 at the selected checkpoint; `same`
broken at 10 of 11 points), never on the new skill. The run stopped at POS2 per
the freeze. The POS1-conditional continuation arms authorized above WERE
executed (uniform16 vs declared POS1 quota, seeds {80,81,82}, same verified
parent): **all six arms FAILED the combined gate**; failed metrics per arm were
attributed at selection — `same` clipped in 5/6 arms, `position3` in 5/6,
`position2` in 3/6, `copy_sequence` in 3/6. The single passing run was the
rebuild seed. Token totals for rebuild stages 1–2 could not be recovered and
are recorded as unavailable, not estimated. The final aggregation JSON was
reconstructed read-only via `recover.py` after a Path-serialization crash (no
weights reset, no re-training; fingerprints re-verified). Per-checkpoint gate
evidence: research/comparison-rebuild/gate-table.json; arm attribution:
research/comparison-rebuild/arms-summary.json. See
research/comparison-rebuild/REVIEW.md.
