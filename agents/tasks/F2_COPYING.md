# F2 qualification (N2) — preregistered identity/copying experiment

**Status: preregistered 2026-11-12 — committed BEFORE any F2 training.** No F2
experiment may run until (a) this contract is merged, (b) the acceptance
branch PR for issue #80 is merged, and (c) the owner explicitly green-lights
the run. Contract authority: the
[learning contract](../../docs/product/LEARNING_CONTRACT.md) (F2 row:
*"novel combinations, withheld lengths/shapes, per-length results and F1
retention"*), [issue #80](https://github.com/Orchard254/Mentra-Ai/issues/80)
(first accepted student), and the
[DELIVERY_PLAN](../../docs/product/DELIVERY_PLAN.md) curriculum gate. Gate
track: Academy curriculum (supports G01.2-style sequential new-dataset
transition evidence; it is **not** a G08 scientific graduation).

Prior-skill inventory required by this stage: **[F1/CODE]**. Any replay is
disclosed and measured (see Arms and replay).

## Hypothesis

The accepted F1/CODE student (parent `F1/CODE-20261112`, weights `ee76ca7a…`)
can acquire identity copying of arbitrary byte-symbol sequences over the
familiar 16-symbol alphabet, on unseen combinations and unseen lengths,
**without regressing F1/CODE mastery**, at a lower new-skill acquisition cost
than a matched scratch student (or, failing that, with the difference
recorded honestly). Negative results are preserved and block promotion.

This is one bounded competency. It is not K0, not general language, and not a
continual-learning proof.

## The task

Prompt: `COPY <sequence>=` → the answer is **the sequence itself**, for
sequences of length 1–6 over the alphabet `ABCDEFGHIJKLMNOP`. Identity copying,
not composition (K1) and not comparison (F3). Every label is recomputed by a
trivial deterministic oracle; the examination categories are preregistered so
a single accuracy number cannot hide a slice failure:

| category | items | note |
|---|---|---|
| `length:1` … `length:6` | 160 each | per-length results, withheld combinations |
| `shape:all_unique` | 160 | every symbol distinct |
| `shape:uniform` | 160 | all symbols identical (copy of N×X) |
| `shape:contains_repeat` | 160 | at least one repeated symbol |
| `shape:first_eq_last` | 160 | first and last symbols equal |


6 per-length categories × 160 = 960, plus 4 structural × 160 = 640, for a
total development examination of **1600** fresh items (every category ≥128),
all operands disjoint from teaching, validation and confirmation prompts.
Answer is graded by exact match after termination-checked generation, as in
F1. Training/exam hygiene identical to F1: teaching set disjoint from
validation and examination; labels recomputed by the oracle; the lesson
module fails closed on wrong labels, overlap or thin categories
(`validate`-style audit). Layout contemplated: new module
`src/mentra/data/copying.py` in the `data` domain (requires adding it to
`architecture/modules.json` `allowed_initial_py` + `docs/architecture/MODULES.md`).

## Splits (frozen seeds, decided now)

| split | size | use |
|---|---|---|
| teaching | 384 | training only (lengths 1–6; every symbol first-positioned per length; varied repeats) |
| public validation | 256 | **selection only**, never an examination |
| withheld development examination | **1600** | opened once per arm, after training |
| F2 frozen confirmation | **1600** | separate protocol freeze + one scoring pass, a precondition of any acceptance decision |
| F1 retention examination | 1120 | fresh F1 items, generator seed 20261124, verified disjoint from F1 lesson prompts **and** from the 20261115 frozen confirmation items; opened only to measure retention before/after |

Lesson data seed **20261122**; F2 confirmation seed **20261123**; F1-retention
seed **20261124**; continuation data/optimizer seeds **20261131, 20261132,
20261133**; scratch-arm seed **20261121**. Learned mappings are in the answer
alphabet already within the input alphabet (copy), so the constant-response
control is weak by construction; a *first-symbol echo control* (answers with
input[0] only, correct for prefixes) is preregistered as an additional
diagnostic, plus the global constant `A` control.

## Arms (all scored on the same development examination and F1-retention exam)

| arm | parent | purpose |
|---|---|---|
| `accepted-f2-replay` ×3 | accepted F1 child | **primary**: preregistered F1 replay, 2 F1 teaching items per 14 F2 items (12.5%), counted exactly |
| `accepted-f2-noreplay` ×3 | accepted F1 child | disclosed ablation: same lesson, **no** F1 labels replayed; isolates forgetting vs absence of replay |
| `scratch-f2` | fresh init, seed 20261121 | matched-budget control: does prior F1 knowledge change F2 acquisition? |
| `accepted-no-update` | accepted F1 child, no optimizer steps | control; must show 0 updates and fail the exam |
| `accepted-baseline` | accepted F1 child, no training | control: F2 exam scored before any F2 exposure |

Selection of the proposed checkpoint per arm: public validation only, on the
F2 exam generator-free validation split (never the examination). F1-retention
exam is opened **before** and **after** F2 training for every arm, exactly two
openings, disclosed and measured (pre must be 1.000; post is the retention
measurement).

## Pass rule for F2 development qualification (preregistered)

1. All preregistered F2 categories: accuracy ≥ **0.95**, ≥128 items, beaten
   against both preregistered constant controls, full answer termination,
   `learned_mapping` readiness verdict fully verified, retention-aware
   classifier passing.
2. F1 retention: every F1/CODE category ≥ **0.95** accuracy, termination
   1.0, before/after reported (delta per category, with Wilson 95%
   intervals). Any category < 0.95 → the arm **fails**; no acceptance, no
   promotion, bounded remediation only, and rollback to the accepted parent
   is the default outcome.
3. 2 of 3 replay-arm seeds must pass (1 and 2; the no-replay ablation is
   reported but is not gated).
4. Reported costs per arm: optimizer steps, loop iterations, answer tokens,
   F1-replay tokens replayed (exact counts), wall time, extra storage.
   Marginal F2 cost and all-in (F1 + F2) cost reported separately, including
   the scratch arm; no efficiency claim is made without matched-cost data.

## What acceptance requires (NOT granted by this contract)

1. The F2 development qualification passes (rule above).
2. The F2 **frozen confirmation**: a separately frozen, independent, 1600-item
   confirmation protocol (`research/f2-confirmation/`), committed **before**
   any candidate is scored on it; scored exactly once; same pass rule; F1
   retention measured on the fresh child.
3. Independent review of the full evidence chain (development + confirmation
   + lineage + retention) acknowledging the manifest update.
4. Owner decision to accept the F2 child as the next accepted checkpoint
   (registry entry appended, `officially_accepted: true`, immutable
   parent/child lineage) — **never** automatic; `officially_accepted` stays
   false everywhere until then.

## Failure and rollback policy

- Any retention failure or exam failure: arm is rejected; the accepted F1
  parent remains the lineage root; no silent reset, no post-hoc threshold
  changes, no sealed-exam tuning. Failure evidence is committed as-is.
- If all trained arms fail, the F2 design goes to a design review (two
  distinct failed approaches trigger one), not unbounded retries.
- Replay may be tuned upward only as a **disclosed** amendment with both
  arms re-examined; deletion of the no-replay arm is not allowed.

## Explicitly NOT claimed / deferred

- No claim about K0 or beyond, natural language, phonics, or copying of
  previously unseen symbol alphabets.
- No claim that copying demonstrates reasoning, compositionality, or
  continual learning; one bounded competency on one bounded task family.
- F3 (formal comparisons) remains unauthorised until F2 acceptance.
- The scratch arm's result is reported whether positive or negative; either
  way it is not a promotion decision.
- F2 development scores are never sufficient for acceptance; the frozen
  confirmation and the owner decide.

## Preconditions for the run (all mandatory)

1. Issue #80 executed: accepted artifact + manifest verified and registry
   enforced (done 2026-11-12; report `research/f1-acceptance/REPORT.md`).
2. This PR merged to `main`.
3. Owner green-light for the F2 run (new bounded issue to be opened at
   activation per program policy).
4. Prior checks: `pytest -q`, `mentra doctor`, ruff on changed files; lineage
   re-verified before training; child lineage verified after.

## Required artifacts when the run happens

`research/f2-qualification/` with protocol + results evidence (JSON, no
weights), per-arm training evidence, F1-retention pre/post records, cost
tables, preserved rejected arms, a review report, and an issue comment with
exact commands and exit codes. The acceptance manifest registry is updated
only at step 4 of the acceptance gate, after the owner's decision.
