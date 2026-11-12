# Failure diagnosis - what actually went wrong, and what to do next

Date: 2026-11-12. Base: `main` @ `8cfa7b0`. Branch: `research/failure-diagnosis`.
Contract: [`agents/tasks/FAILURE_DIAGNOSIS.md`](../../agents/tasks/FAILURE_DIAGNOSIS.md).
Evidence: [`archive-classification.json`](archive-classification.json),
[`instrument.json`](instrument.json), [`hard-category-scale.json`](hard-category-scale.json),
[`hard-category-set.jsonl`](hard-category-set.jsonl).

**Gate:** this graduates no gate. It is the prerequisite diagnosis the learning
contract requires before F1-F4 are qualified, and it certifies no skill.

## The question, in plain terms

Dozens of lessons failed. The old reports only said *which gate* failed. This
diagnosis re-measures the real artifacts and the archived evidence to say
*why*: was the training broken, did the student merely memorise, or did it
forget what it already knew?

## The three instruments

| instrument | what it measures | file |
|---|---|---|
| archive classification | every recorded attempt (47) and which gate failed | `classify_archive.py` |
| checkpoint instrumentation | the real archived checkpoints: taught, unseen, and every other skill on parent and child, judged by the readiness verdict **and** by the retention-aware classifier | `instrument_checkpoints.py` |
| scale examination | the same checkpoints on 128 fresh items per hard category instead of 16 | `hard_category_scale.py` |

The decision rules are in `src/mentra/evaluation/diagnosis.py` and are
unit-tested; a missing measurement is never a pass. Every checkpoint is also
judged with the **readiness verdict of PR #74**, so the diagnosis uses the
instrument the learning contract names, and the two views are reported side by
side rather than merged.

**Two gates, not one.** The instrument applies the project's own 0.95
per-metric qualification (accuracy plus every required class and hard
category). The archived routing gate was stricter: it also required **1.0000**
on its 16-row context and cohort metrics. This report therefore says which
gate produced a number; the instrument's verdict is not a replication of the
archived gate and is never presented as one.

**Two verdicts per checkpoint where the evidence allows it.** The PR #74
readiness verdict (aggregate accuracy, terminated answers, constant-response
control) says `learned_mapping` for the **six of nine** checkpoints whose
archived run record still exists; the three without a recorded step count
(`imported SAME` and the two rebuild checkpoints) are judged by the
retention-aware classifier only, and their readiness verdict is reported as
absent rather than guessed. Where the two verdicts exist they differ
usefully: the readiness verdict judges the *new skill*, the classifier judges
whether the attempt is *reusable*. One caveat is reported with the verdict:
the loss history of these archived runs no longer exists, so the readiness
verdict's loss check is recorded as **unverifiable**
(`fully_verified: false`) rather than as a failure.

**The retrospective checks use measured facts only.** The readiness verdict is
computed from the *real* termination count of every scored split, and the
taught answers are re-keyed by a verifier that recomputes the answer from the
prompt alone, never from the stored key. Across all nine checkpoints the
recomputed key matched the stored key on every row (0 mismatches, 0
unverifiable rows), and every scored split terminated all of its answers. A
key that could not be recomputed would be reported as unverified and would
withhold the learned-mapping claim.

**The prior-skill inventory is declared, not assumed.** Every archived
checkpoint records `officially_accepted: false`: the archive contains no
promoted student. The inventory the classifier checks is therefore the set of
skills the **measured parent checkpoint** had mastered, and it is labelled as a
mastery inventory, not an acceptance inventory. Skills the parent never
mastered are reported separately as historical - they get no retention record
and can never be reported as forgotten. The instrument also reports when a
historical skill was mastered earlier in the lineage and lost *before* the
attempt under examination: `combine` and `same` were mastered at the lineage
root and were already lost when the position2 remediation began, which is why
they are historical there and a forgetting cause in the position1 remediation.

## Answer 1: training never failed

**0 of 47 recorded attempts** failed because the optimizer did not move the
weights. Every attempt that recorded the evidence applied optimizer steps
(100 to 1200; 10 attempts below 400 were the short foundation lessons, the
position1 remediation and the early routing protocols) and changed all 28
parameter tensors; the six attempts without that record are the rebuild arms.
The optimizer was never the problem.

## Answer 2: memorisation without generalisation happened once, and it was real

The comparison-repair SAME lesson is the clearest case. Its training loss fell
to 0.032 while its own examination stayed at 0.688, with the hard categories
at 0.53 (`first`), 0.72 (`middle`) and 0.53 (`last`). The student fitted the
taught answers and never learned the rule "two strings differ in exactly one
position".

The SAME checkpoint that the whole relation effort rests on shows the same
*aggregate-versus-category* gap and the instrument classifies it as
**`memorized_without_generalization`**: it reproduces 0.977 of the taught
answers and answers 0.992 of unseen operands, yet a required hard category
fails at 0.9375 on the unseen split (and two categories fail on the taught
split), so the rule was not learned - only the easy pattern was. The other
SAME lesson of the foundation ladder (length-2 operands) scores 0.109 on the
same student. The aggregate number hid both; the per-category number did not.

## Answer 3: forgetting is the biggest real effect, and the gates missed it

The position1 remediation was recorded as **PASSED**. Measured on the same
public splits, against its own parent, it had lost:

| skill | parent | after teaching position1 |
|---|---|---|
| same | 0.992 | **0.828** |
| combine | 1.000 | **0.875** (an 8-row exhaustive set: one item lost) |

At 128 fresh items per category the same checkpoint scores 38/128 on
`same/middle`, 51/128 on `position2/target_only` and 13/128 on its worst
category, `position3/off_target_both`. The position2 remediation lost more:
`same/middle` 41/128, `position3/target_only` 19/128, worst category
`position3/off_target_both` 5/128.

**The mechanism is visible in the replay quota.** The remediation protocols
replayed `engine`, `copy_symbol`, `copy_sequence` and `symbol` - and the two
skills that collapsed (`same`, `combine`) were exactly the ones left out.
The routing protocol replayed every public skill including `same` and
`combine`: across the four measured routing checkpoints no previously mastered
skill fell by more than 0.008, and the position skills *improved* - for
example `routing v4 seed 80`: position1 0.813 -> 1.000, position2 0.922 ->
1.000, position3 0.813 -> 1.000 (`seed 82`: position1 and position3 reached
0.969).

## Answer 4: most recorded failures were the measurement, not the student

Across the 33 archived failures:

- **23** were a single wrong answer inside a 16-row category (0.9375 against
  a required 1.0000) - the denominator problem the routing report itself
  flagged;
- **25** failed only on previously taught skills, not on the new one, and
  **8** involved the new skill;
- of the **31** failures whose parent checkpoint still exists, **29** demanded
  a skill that had never been mastered at the parent (`position1`,
  `position2`, `position3`) - no lesson could have passed them - while **18**
  failed on a skill the parent *had* mastered: those are the regressions this
  diagnosis calls forgetting. The remaining **2** failures have no surviving
  parent and are reported as unknown rather than guessed.

At 128 items per category the contrast is sharp. The routing checkpoint that
**passed** its gate is below 0.95 on exactly one category (`same/last`,
120/128 = 0.9375, 95% CI 0.88-0.97). The routing checkpoint that **failed**
its gate is below 0.95 on exactly one category (`position3/target_and_other`,
121/128 = 0.945). Both students sit at the same real capability level; the
16-row gate separated them by a coin flip.

| checkpoint | categories below 0.95 (of 20) | worst category |
|---|---|---|
| routing v4 seed 80 (passed its gate) | 1 | same/last 120/128 = 0.9375 |
| routing v4 seed 82 (failed its gate) | 1 | position3/target_and_other 121/128 = 0.945 |
| imported SAME | 6 | position3/off_target_both 1/128 |
| position1 remediation (recorded PASSED) | 11 | position3/off_target_both 13/128 |
| position2 remediation | 9 | position3/off_target_both 5/128 |

## What this means for the product

1. **Do not keep tuning the relation protocols.** The recorded failures were
   mostly gate artefacts; four protocols were tried and the routing lesson
   already reaches 19 of 20 fresh categories. Another parameter search would
   mostly re-roll a 16-row denominator.
2. **Fix retention accounting before teaching anything else.** A lesson that
   omits a skill from its replay budget can silently delete that skill, and
   the archived gates would not see it.
3. **Measure at scale, report intervals, and separate the selection split
   from the reported split.** The student is at ~0.94 on the hardest
   comparison categories; that is a real limit, but only a 128-item category
   can tell 0.94 from 0.99.
4. **The one real capability gap is the one-position-difference comparison**
   (`same/last` 0.9375, `position3/target_and_other` 0.945). That is what
   F3 must still teach, and it must be taught with balanced, verified
   examples of exactly that case.

## The recommended next experiment

**N1 - F1 qualification with a scale-adequate, independently withheld
examination** (preregistered in [`agents/tasks/FAILURE_DIAGNOSIS.md`](../../agents/tasks/FAILURE_DIAGNOSIS.md)):

- F1 is the next learning stage in the binding order and has no certificate
  today; PR #74 is F0 evidence only.
- One input-dependent rule with oracle-verified labels; checkpoint selection
  on a selection split, reported score only from a withheld examination.
- At least 128 fresh items per category, operands disjoint from all teaching
  and validation data, labels re-verified, constant-response control reported
  beside the score, Wilson interval per category.
- The PR #74 readiness verdict applied to the run, so the outcome is
  `failed_training`, `memorized_only` or `learned_mapping` - never a bare
  accuracy number.
- Three fixed seeds; pass rule: every category at 0.95 or better, at least
  2 of 3 seeds, constant-response control beaten.

**Rules this diagnosis imposes on F2 and F3:** examinations of at least 128
items per category; retention measured on *every* previously accepted skill
with never-learned skills reported separately; every previously accepted skill
included in the next lesson's replay quota; the reported score from a withheld
examination only; no gate may demand a skill that no lesson ever taught; and
every retention check must declare the prior-skill inventory it is covering,
so that a missing, duplicated or unmarked record can never be read as a pass.

## Follow-up repair (Issue #77)

An independent follow-up review of PR #76 found two latent fail-open risks in
these reusable classifiers. Both are now closed, and the instruments were
re-executed; the historical findings above did not change.

1. **An omitted retention inventory could be read as a pass.** The classifier
   now *requires* the caller to declare the prior-skill inventory - as skill
   names or as an explicit count, where `0` is an explicit first-skill case.
   The retention records must cover that inventory exactly: a missing row, a
   duplicated row, a row for a skill outside the inventory, or a row that does
   not state whether the parent had mastered the skill all make the attempt
   `retention_not_measured` instead of `passed`. Never-mastered skills are
   reported in a separate historical list and are never given an invented
   retention record.
2. **Retrospective readiness checks used synthetic observations.** The
   instrument now forwards the *measured* termination count of every scored
   split instead of assuming every answer terminated, and it recomputes the
   taught answer key from the prompt with an independent verifier instead of
   re-sending the stored score as the oracle. A key that cannot be recomputed
   is reported as unverified, and an unverified key withholds the
   learned-mapping claim (`fully_verified: false`).

Negative regression tests cover both: a missing inventory, a duplicated row, a
missing row, a row for a skill outside the inventory, a row without a mastery
statement, deliberately unterminated but otherwise correct answers, a
mismatched teaching answer and oracle, and an unverifiable answer key. In
every case a false pass is impossible.

## Honest limits

- The diagnosis is read-only. No checkpoint was retrained, no weight changed,
  nothing promoted.
- The checkpoint instrumentation needs the archived checkpoints, which live
  outside Git; a reviewer without that folder can still verify the archive
  classification and the scale script, but not re-score those nine files.
- The scale examination uses one generator for the fresh operands. It is
  verified disjoint from every committed prompt and every label is checked
  against the oracle, but it is not an independently authored examination.
- The population is 47 attempts: the foundation ladder (4), the comparison
  repair (1), the rebuild arms (6), the two position remediations (2) and the
  34 routing runs. The recorded experiments in `retention-allocation`,
  `reliability`, `scaffold-public-run` and `learning-readiness` are **not** in
  this population; they were not re-scored here, and no claim is made about
  them.
- The instrument's gate is the project's 0.95 per-metric qualification, while
  the archived routing gate also required 1.0000 on its 16-row context and
  cohort metrics. The instrument therefore reports `passed` for checkpoints
  the archived gate rejected (`rebuild position2`, `position2 remediation`,
  `routing seed 82`); that is a difference of gate, not a contradiction, and
  both numbers are reported.
- The parents of the foundation ladder and of the comparison repair no longer
  exist, so two of the 33 failures have no measured parent and are reported as
  unknown rather than classified.
- 47 archived attempts are not a random sample; they are the attempts this
  project chose to run, and the protocol versions that were abandoned are
  not represented.
- At 128 items per category a 0.95 threshold still has a wide interval
  (0.94 is inside the interval of a true 0.96); the intervals are reported so
  this stays visible.

## Cost

- Three read-only scripts, about 14 seconds of CPU in total (measured 2.6-2.8 s
  archive classification, 6.7-7.1 s checkpoint instrumentation, 4.1-4.4 s scale
  examination), no GPU, no network, no paid service, no weights written.
- Evidence: 47 classified attempts, 9 instrumented checkpoints, 20 fresh
  categories x 128 items x 5 checkpoints.

## Preserved and reproducible

- `classify_archive.py` - archive-wide classification.
- `instrument_checkpoints.py` - per-checkpoint memorisation, generalisation and
  forgetting measurement.
- `hard_category_scale.py` - fresh 128-item-per-category examination.
- `archive-classification.json`, `instrument.json`, `hard-category-scale.json`,
  `hard-category-set.jsonl` - the evidence.
- `src/mentra/evaluation/diagnosis.py` - the decision rules (unit-tested).
