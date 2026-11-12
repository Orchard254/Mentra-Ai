# Targeted public replay enables continuation; hard-negative goal still unmet

Owner requested continued training after PR65. Base cc748b12a885eae9a69e641a3ffc73fbcfabdd85.
Protocols frozen before each phase: RETENTION_ALLOCATION.md and
RETENTION_CONTINUATION.md. Original model118528parameters unchanged. No reserved
confirmation read; no independently confirmed mastery or official acceptance.

## Replay allocation experiment

All arms start from the exact same public-passing position1 weights, seed66,
AdamW .001, reset optimizer, batch32, cap1000steps, public checks every100steps.

| Arm | Current position2 | Earlier symbol/position1 | Steps | Public gate |
|---|---|---|---|---|
| 8uniform replay |127/128|237/256;120/128|1000|Failed retention |
| 16uniform replay |126/128|256/256;127/128|700|Passed |
| 16targeted replay |127/128|256/256;128/128|500|Passed |

Targeted quotas per batch: symbol6,position1six,copy_sequence2,engine1,copy_symbol1.
Binary new and old quota samples balanced. Each new batch has16examples in both
16-replay arms. Uniform8 reproduces prior failed checkpoint's exact weight
fingerprint, verifying unchanged legacy sampling despite the helper refactor.
Targeted versus uniform16 shows a scoped single-seed public acquisition difference;
unequal early stopping and adaptive public validation preclude broad efficiency
claims. Uniform8 versus uniform16 also changes old/new ratio, not just allocation.
Copying after targeted arm124/128 (96.875%), above95% threshold.

## Procedural continuation

Continued targeted candidate, declaring fixed16-slot review schedules before run.
Same student weights, explicit parent hashes, optimizer reset at each boundary.

| Stage | Public new-skill score | Steps | Declared per-class/retention gate |
|---|---|---|---|
| Position3 |128/128|1000|Passed |
| Boolean ALL |8/8|800|Passed finite reproduction |
| Whole-string SAME |126/128|200|Passed declared public per-class check |

Final retention: copy128/128, single-symbol equality256/256, each position126/128,
Boolean ALL8/8, engine3/3 and single-symbol copy16/16. These are public validation
checks repeatedly queried during selection; finite inventories are reproduction
checks. They do not demonstrate independent confirmation or unseen byte tokens.

Additional public audit after selection: SAME negatives first-only14/16 (87.5%),
middle-only16/16,last-only16/16,all-different16/16; equal64/64. Both remaining
errors were first-only differences. This audit did not select a checkpoint or
trigger another retry. The run's frozen per-class check passed, but the broader
comparison target requiring≥95% in EVERY negative-position subgroup remains
FAILED. Status must not be reported as full comparison mastery or Academy pass.

## Costs, artifacts and verification

This work:4200optimizer steps across3arms+3continuation stages,75200new and59200
replay example presentations;285797answer tokens trained. Sum fit-loop52.504s
excludes setup, data generation, tests, initial/boundary scoring and serialization.
These costs are additional to all previously reported foundation/scaffold teaching.
Single seed only; no paid compute/API or extra model parameters.

Final unaccepted SAME candidate saved separately under library_file_id
libfile_39e6293404548191933db0ffc8caabdc. Native digest/parent hashes in results.
Earlier position1, targeted position2 and Boolean candidates remain preserved in
local run folders; origin position1 is also backed up as recorded in PR65.
Latest candidate is provisional and fails broader hard-negative qualification.

Executed commands:
    .venv/bin/python research/retention-allocation/run.py
    .venv/bin/python research/retention-allocation/continue_public.py
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/pytest -q
    .venv/bin/ruff check src/mentra/training/lessons.py
    .venv/bin/python -m build --no-isolation

56tests pass; new sampling helper verifies exact skill/label quotas and invalid
budgets. Prior native weight-update, continuation, safe checkpoint and blocking
tests remain passing. Ruff and package build pass. All maintained sources remain
under400lines, original model/tokenizer hashes unchanged. No extra dependencies.

## Next bounded decision

Use public diagnostics to separate first-position equality from instruction/length
interference. Keep declared replay protection for prior skills. Before another
whole-SAME qualification attempt, freeze first-only negatives as an explicit
selection gate alongside per-class/retention gates, with independent fresh
confirmation still unopened. Do not tune directly against reserved cases or
claim fewer all-in learning costs from500versus700steps in one adaptive trial.
Revert this PR for code rollback; restore recorded prior candidate for weight
rollback. Original exact-corpus recovery and archived evidence stay intact.
