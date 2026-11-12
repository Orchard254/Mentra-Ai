# Design review 2 - why the comparison lessons interfere, and what to do next

Date: 2026-11-12. Trigger: two complete enforced approaches to the same
hypothesis failed in a row (PR #70 position2 remediation; PR #72 comparison
rebuild stage 2). Evidence: `research/comparison-rebuild/` (rebuild report,
per-checkpoint gate table) and the audit below.

## The measured failure

From `research/comparison-rebuild/gate-table.json` (every checkpoint of both
stages scored against the frozen boundary):

| Stage | checkpoints | passed the combined gate | new skill >= 0.95 |
|---|---|---|---|
| position1 | 11 | **1** (step 500) | 9 / 11 |
| position2 | 11 | **0** | 11 / 11 |

The new skill is learned easily. What fails is *retention*: teaching a position
skill breaks skills that were already there. In the position2 stage, `same`
broke at 10 of 11 checkpoints, `position3` at 6, `copy_sequence` at 6. No
checkpoint of that lesson satisfied the boundary.

## Root cause (measured, not assumed)

`research/comparison-design-review/interference_audit.py` and
`conflict_analysis.py` compare the committed public data and the preserved
baseline scores.

1. `SAME a b=` asks "are the two strings identical?". `POSk a b=` asks "do
   position k and position k match?". When two strings differ *outside*
   position k, the two operations disagree on the **same operand pair**:
   SAME says 0, POSk says 1.
2. There are 96 such conflicting operand pairs in the teaching data (32 per
   position lesson) and 48 in the held-out validation data (16 per lesson).
3. The validation `off_target_positive` context of every position lesson is
   **exactly** those 16 conflicting pairs - all 16 rows, every lesson.
4. The verified parent is perfect everywhere else and fails exactly there:

| Skill | context | parent |
|---|---|---|
| position1 | off_target_positive | 5 / 16 |
| position2 | off_target_positive | 11 / 16 |
| position3 | off_target_positive | 4 / 16 |
| position1/2/3 | identical_positive, target_only_negative, target_with_other_negative | 15-16 / 16 |
| same | 3:first cohort | 15 / 16 |

So the student cannot yet answer "are these identical?" and "does position k
match?" differently for the *same two strings*. It can only route on content,
and when it is taught to prefer one answer for a pair structure it breaks the
other. That is the interference mechanism, and it explains every failed
approach so far.

Audit result: no training pair or operand leaks into any validation split, so
this is not a measurement artefact.

## Options

**A. Operation-routing lesson with twin batches (recommended).**
Teach the discrimination explicitly. One bounded lesson built from the
conflicting pairs only: each group holds the SAME-labelled row and the
position-labelled row for one operand pair, and the batch sampler always draws
whole groups, so the same two strings appear in one optimizer step with two
different answers. The student then cannot satisfy either member by memorising
the content and has to route on the operation prefix. All previously trained
skills (including `same` and the three position skills) are replayed in the
same batch, and the gate is unchanged.
Cost: one lesson, 1,000 steps, ~30 s CPU. No new dependency, no architecture
change: one data helper and one grouped draw in the owned data and training
modules.
Risk: 118,528 parameters may be too few to hold two answer rules plus the
copying skills. If the routing lesson is learned but retention still breaks,
the limit is capacity, not method.

**B. More replay, smaller learning rate, more steps.**
Rejected by the evidence: the new skill already reaches >= 0.95 at 11 of 11
checkpoints, so the new skill is not under-trained. The loss is in retention,
and more rehearsal of the same conflicting labels does not create the missing
discrimination; it only slows the damage. It also spends the largest budget
on the least informative axis.

**C. Loosen the boundary for the still-weak skills.**
Rejected: the boundary exists to protect retention, and the objective asks for
skills to be preserved. Lowering it would convert a real interference problem
into a green report without teaching anything.

**D. Architecture change (explicit operation-code conditioning, or a larger
student).**
Kept as the fallback if A fails on capacity grounds. It needs an ADR, a clean
scratch baseline and a re-run of the whole comparison ladder, so it is not the
cheap next step. It would be the right response to a measured capacity wall.

**E. Disjoint operand pools for the position lessons and the SAME lesson.**
Rejected: it removes the conflict from the teaching data instead of teaching
the discrimination. The held-out exam still contains conflicting pairs, so the
student would meet the same ambiguity at assessment time with no way to
resolve it, and the exam would measure the conflict rather than the skill.

## Recommendation

Option A, pre-registered in [`agents/tasks/ROUTING.md`](../../agents/tasks/ROUTING.md),
then executed once on the verified preserved parent.

## What would falsify the recommendation

- If the routing lesson reaches its own held-out conflict pairs (48 unseen
  conflicting pairs, both members from validation pools) but the three
  position lessons still lose `same` or the copying skills, then the wall is
  capacity and the next step is Option D with an ADR.
- If the routing lesson does not reach its own held-out pairs at all, the
  student cannot separate the two operations at all, and the position lessons
  must not be attempted before the SAME lesson is re-taught on its own.
- If the result holds for one seed and fails for others, the method is real
  but fragile, and it is reported that way - not as a capability.

## Honest limits of this review

- The conflict explanation is measured on one student and one public dataset.
  It predicts the interference pattern seen in every prior attempt, but it is
  a mechanism hypothesis, not a proof.
- No sealed confirmation data was read, and none is needed to test the
  mechanism: the public conflict pairs are sufficient and are held out from
  training within this protocol.
