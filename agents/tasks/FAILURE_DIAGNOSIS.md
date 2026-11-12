# Failure diagnosis and the next experiment (F-stage prerequisite)

Base source commit: `8cfa7b0` (main, PR #75). Branch: `research/failure-diagnosis`.
Owner authorization: current session, 2026-11-12.

## Why this task exists

The binding learning contract requires, before K0: *"diagnose the previous
foundation/relationship failures with the readiness instrument, independently
qualify F1-F4 in order and implement auditable new-lesson continuation"*
([`docs/product/LEARNING_CONTRACT.md`](../../docs/product/LEARNING_CONTRACT.md)).
The archived foundation, comparison and routing protocols produced a long list
of failures whose cause was never identified: the reports say a gate failed,
not why. This task answers that question with measurements, and then fixes the
experiment design so the next stage can be run once and believed.

## The question

For every recorded attempt, which of these produced the failure?

1. **failed training** - the optimizer never moved the weights, or the taught
   examples were never reproduced;
2. **memorisation without generalisation** - the taught examples were
   reproduced but unseen items were answered wrongly;
3. **forgetting** - a previously *mastered* skill fell below its boundary
   while the new skill was being taught.

A fourth bucket is reported separately and must not be hidden inside the
first three: **never learned** - a skill that the parent had never mastered,
so a gate demanding it was asking for something that was never taught.

## Method (fixed before the measurements were read)

Three read-only instruments, none of which trains or promotes anything:

1. **Archive classification** (`research/failure-diagnosis/classify_archive.py`)
   over every recorded attempt (47 in total: the foundation ladder 4, the
   comparison repair 1, the rebuild arms 6, the two position remediations 2 and
   the 34 routing runs). For each failure it records which gate failed (new
   skill or previously taught skill), whether that skill had ever been
   mastered at the parent - read from the *measured* parent checkpoint when
   that parent still exists, and reported as unknown when it does not - and
   whether the shortfall was a single wrong answer inside a 16-row category.
2. **Checkpoint instrumentation**
   (`research/failure-diagnosis/instrument_checkpoints.py`) re-measures the
   real archived checkpoints (outside Git) with one consistent instrument:
   the lesson's own teaching split, its own unseen split, and every other
   public skill measured on the parent and on the child, so forgetting is a
   measured drop. A skill the parent never mastered is never counted as
   forgotten. Every checkpoint that still has an archived run record is judged
   **twice** - by the readiness verdict of PR #74 (aggregate accuracy,
   termination, constant-response control) and by the retention-aware
   classifier - and both verdicts are reported; a checkpoint with no archived
   step record is judged by the classifier alone and its absent readiness
   verdict is reported as absent, never guessed.
3. **Scale examination** (`research/failure-diagnosis/hard_category_scale.py`)
   scores the same checkpoints on a fresh examination set with 128 items per
   hard category instead of 16, with Wilson intervals, after verifying that no
   prompt in it appears in any committed public data.

The decision rules live in `src/mentra/evaluation/diagnosis.py`
(`classify_failure`) and are unit-tested: `failed_training`,
`training_not_measured`, `teaching_not_reproduced`,
`memorized_without_generalization`, `forgetting`, `retention_not_measured`
and `passed`, with a missing measurement never a pass.

**Fail-closed retention inventory (Issue #77 repair).** The caller must
declare the prior-skill inventory it is responsible for, either as skill names
or as an explicit count (`0` is an explicit first-skill case). An omitted
inventory is never read as "there were none". The retention records must
cover that inventory exactly: a missing row, a duplicated row, a row for a
skill outside the inventory, or a row that does not state whether the parent
had mastered the skill all yield `retention_not_measured`, never `passed`.
Skills that were measured but never accepted are reported in a separate
historical list, receive no invented retention record, and can never be
reported as forgotten.

**Measured retrospective checks (Issue #77 repair).** The readiness verdict
receives the *measured* termination count of every scored split and an answer
key recomputed from the prompt by an independent verifier, never the stored
key. A key that cannot be recomputed is reported as unverified and withholds
the learned-mapping claim.

**Declared gate difference:** the instrument applies the project's 0.95
per-metric qualification; the archived routing gate additionally required
1.0000 on its 16-row context and cohort metrics. The instrument's verdict is
therefore not a replication of the archived gate, and no claim is made that a
checkpoint the instrument passes would have passed the archived gate.

## What is explicitly NOT claimed

- No curriculum mastery, no F1/F2/F3 certificate, no promotion, no Academy
  graduation. This diagnosis graduates no gate.
- No claim that a checkpoint is a good student beyond the measured splits.
- No claim that the archived protocols were dishonest: they recorded what
  their gates measured; the finding is that the gates could not see the
  causes.
- No new training was run for this diagnosis, and no weight was changed.

## Findings (see the report for the numbers)

1. **No recorded attempt failed because of training.** Every attempt applied
   optimizer steps (100 to 1200) and changed all 28 parameter tensors; the
   six attempts that recorded no optimizer evidence are the rebuild arms.
2. **Memorisation without generalisation is real but rare.** It is the
   comparison-repair SAME lesson, where training loss fell to 0.03 while the
   hard one-position-difference categories stayed at 0.53-0.72. The SAME
   checkpoint the relation work rests on is classified
   `memorized_without_generalization` as well: it reaches 0.98-0.99 in
   aggregate while a required hard category fails on the unseen split.
3. **Forgetting is the largest real effect, and the gates missed it.** The
   position1 remediation was recorded as PASSED while the SAME skill fell
   from 0.99 to 0.83 and `combine` from 1.00 to 0.88; at 128 fresh items per
   category the same checkpoint scores 13/128 on its worst category. The
   mechanism is visible: the replay quota of the remediation protocols
   omitted `same` and `combine`, while the routing protocol replayed every
   public skill and lost nothing measurable.
4. **Most recorded failures were measurement artifacts.** 23 of 33 failures
   were one wrong answer inside a 16-row category against a required 1.0000;
   25 of 33 failed only on previously taught skills and 8 involved the new
   skill; of the 31 failures with a surviving parent, 29 demanded a skill
   that had never been mastered (`position1`, `position2`, `position3`) and 18
   failed on a skill the parent had mastered - those are the regressions.

## The recommended next experiment (preregistered here)

**N1 - F1 qualification with a scale-adequate, independently withheld
examination.** F1 is the next learning stage in the binding order and has no
certificate today; PR #74 is F0 evidence only.

- **Lesson:** one input-dependent rule over the familiar 16-symbol alphabet,
  taught with verified labels from a deterministic oracle.
- **Selection split and examination split are different.** The checkpoint is
  chosen on the selection split; the reported number comes only from the
  withheld examination.
- **Examination:** at least 128 fresh items per category, operands disjoint
  from every teaching and validation item, labels re-verified by the oracle,
  a constant-response control reported next to the score, and a Wilson
  interval for every category.
- **Instrument:** the readiness verdict from PR #74 is applied to the run, so
  the outcome is one of `failed_training`, `memorized_only`,
  `learned_mapping` - never a bare accuracy number.
- **Seeds:** 3 fixed seeds; preregistered pass rule: every category at 0.95 or
  better, at least 2 of 3 seeds, and the constant-response control beaten.
- **Cost:** CPU only, at most 1200 steps per seed, no paid service.

**Update (2026-11-12):** the preregistered N1 contract now exists as
[`agents/tasks/F1_QUALIFICATION.md`](F1_QUALIFICATION.md), with the concrete F1
competency (the F1 code lesson, `src/mentra/data/codes.py`); its outcome is
reported in `research/f1-qualification/REVIEW.md`.

**Rules this diagnosis imposes on F2 and F3** (each needs its own
preregistration and evidence):

- every examination category holds at least 128 items, never 16;
- retention is measured on **every** previously accepted skill, not a subset,
  and a skill the parent never mastered is reported as never learned;
- the replay quota of a lesson includes **every** previously accepted skill,
  because the two measured losses came from omitting `same` and `combine`;
- the reported score comes from a withheld examination, never from the split
  used for checkpoint selection;
- the gate cannot demand a skill that no lesson ever taught.

## Tests required with the change

- `classify_failure` names each cause, refuses a missing measurement, and
  never reports forgetting for a skill the parent never mastered.
- Negative regression tests (Issue #77): a missing accepted-skill inventory, a
  duplicated retention row, a missing retention row, a row for a skill outside
  the inventory, a row without a mastery statement, deliberately unterminated
  but otherwise correct answers, a mismatched teaching answer and oracle, and
  an unverifiable answer key. No false pass is possible in any of them.
- The fresh hard-category set contains no committed prompt and every label
  matches the oracle (integration test).
- The committed instrument evidence records the measured termination count of
  every split and an independently recomputed answer key (integration test).
- The full suite, `mentra doctor` and the build.

## Evidence required

- `research/failure-diagnosis/archive-classification.json`,
  `instrument.json`, `hard-category-scale.json`, `hard-category-set.jsonl`.
- `research/failure-diagnosis/REVIEW.md` as the report.
- Exact commands, exit codes and a test transcript; independent review before
  any certification language is used.
