# Evidence-led training methodology (learned from measured regressions)

This is a living record of *how to train Mentra better*, derived from measured
failures — not guesses. Update it when a new experiment teaches a general lesson.

## 1. The coverage contract (most important rule)

**Every previously accepted skill must appear in BOTH the rehearsal set and the
guard exams of every subsequent lesson.** If either is missing, the skill decays
silently and the ledger still accepts the lesson.

Measured evidence (2026-11-21, read-only probe of the accepted
`V2/comprehension/abstention-contrast`, `508a4420…`):

| Skill | When accepted | Later probe | Cause |
|---|---:|---:|---|
| Patient question (`Who did the X chase?`) | 100% in `semantic_roles` | **0%** | Every later lesson used `role_rows(..., agent_only=True)` in rehearsal and exams |
| Two-fact verification | 97.5% fresh-seed | **76–79%** | The abstention lesson rehearsed single-fact verify only |

Both regressions were invisible to their accepting exams because the exams had
been narrowed to the skill being taught. The acceptance bar was honest but the
**exam suite was incomplete**.

Practical rule: maintain a canonical skill inventory (agent role, patient role,
word classes, transformations, construction, paragraph, facts, passages,
two-fact verify, abstention, greetings, cue-free, G1–G4). Before any run, check
that the lesson's rehearsal covers each item and its exam scores each item. A
new lesson may *add* a skill, never quietly drop one. The
`V2/comprehension/uncertainty-repair` candidate is the first to restore full
coverage (patient + two-fact + abstain all guarded).

## 2. Minimal pairs beat more data or more steps

Two independent gaps were fixed by the same design: make two examples identical
except for the one token that decides the answer.

- Two-fact verification: same subject and question frame; own purpose → `yes.`,
  other fact's purpose → `no.`. A mirrored question without the pair reached
  83% (8/10 errors were `no` answered `yes` — the template match let the model
  skip the purpose check). With the pair: 95% exam / 97.5% fresh-seed.
- Familiar-word abstention: same passage; queried noun in passage → agent,
  absent → `I do not know.`. The parent scored 5/100 on absent familiar nouns.
  With the pair: 97.5% exam / 97.5% fresh-seed.

Why it works: it removes spurious shortcuts (template matching, word
familiarity) so the only learnable signal is the discriminating evidence.

**Decision rule:** when an error analysis shows the model is right for the wrong
reason (shortcut), build a minimal pair around the discriminating token before
reaching for more steps or more data.

## 3. Data diversity beats step budget when retention is tight

Abstention contrast at 3500 steps with 2000 distinct pairs: 93.3% on the
familiar exam (below the 95% bar). Raising to 4000 steps: 94.2%, but retention
rose to +0.362, consuming the +0.40 headroom. Keeping 3500 steps and raising to
**4000 distinct pairs**: 97.5% with retention +0.318.

**Decision rule:** when accuracy is short and retention is near its cap, add
distinct examples at the same step count, not more optimizer steps.

## 4. Use the student's own answers to select the next lesson

The `V2/comprehension/uncertainty-repair` candidate implements an active loop:

1. Probe the accepted parent on large pools with teacher labels.
2. Select rows the model gets wrong. For abstention this is especially useful:
   `I do not know.` on a question whose answer is present in the passage is a
   *miscalibrated uncertainty signal* — exactly the case to study.
3. Train from those rows with full rehearsal; never train on the held-out exam.
4. Verify on separate fresh sets.

This is the curriculum-level form of "use evidence and uncertainty to guide
further learning", with no new parameters, no retrieval loop and no reserved
modules (which the adjudication deferred to the owner boundary).

## 5. Diagnose before coding

Every successful change this week started with a read-only measurement that
distinguished competing hypotheses:

- Role probe: identity encoded (0.82 held-out vs ~0.5 shuffled control) →
  readout bottleneck, not missing representation. This ruled out adding a
  role-binding module.
- Gradient interference: cosine 0.0402 → no destructive interference, so the
  fix was data design, not gradient masking.
- Error breakdown of the mirrored verification arm: 8/10 errors were `no`
  answered `yes` → the specific shortcut to break with a minimal pair.
- Abstention probe split by answerable/unanswerable: answerable worked, absent
  familiar nouns failed → the decision, not surface form, was the gap.

**Decision rule:** measure which of at least two competing explanations fits
before changing code. Record the rejected explanation with its evidence.

## 6. Preserve the negative record

Rejected candidates stay in the ledger and docs with their scores. A failed arm
is data for the next hypothesis, not something to overwrite. Examples kept:
three role-transfer arms, three readout micro-update configurations, generic
and mirrored two-fact verification, confounded and over-budget abstention arms.

## 7. Boundaries that need owner direction

- Capitalised/plural agents and unfamiliar-noun role selection remain at 0–11%.
  The probe says the information exists but is not read out. Whole-model
  readout micro-updates were tried and rejected. A readout-specific mechanism
  (e.g. targeted update of the final-token → output-head pathway) is a
  training-policy/architecture change: propose it with a rationale and a fixed
  gate, never smuggle it into a data lesson.
- Never widen the +0.40 retention tolerance for an architecture experiment.
- Never claim hosted CI passed; local verification only.
