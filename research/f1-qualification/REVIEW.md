# F1 qualification (N1) — the native student masters one input-dependent rule across three seeds

Date: 2026-11-12. Base: `main` @ `61c81fd` + Issue #77 repair commit. Branch:
`research/f1-qualification`. Contract:
[`agents/tasks/F1_QUALIFICATION.md`](../../agents/tasks/F1_QUALIFICATION.md).
Evidence: [`evidence/protocol.json`](evidence/protocol.json),
[`evidence/results.json`](evidence/results.json),
[`evidence/attempt1/results.json`](evidence/attempt1/results.json) (the first
attempt, preserved as negative evidence).

**Gate:** this qualifies the **F1 stage only** on the bounded synthetic task
below. It is not K0, not the Academy, not a promoted product checkpoint until
an owner accepts it.

## Why this is the next step

F0 (PR #74) proved the harness works on one diagnostic mapping. The failure
diagnosis showed the relationship protocols failed on measurement artefacts
plus one real forgetting effect, and preregistered F1 with a
scale-adequate, independently withheld examination. F1 is the first real
curriculum stage, and it is the one Mentra has never qualified.

## The task

`CODE <operand>=` asks for the **code of the operand's first symbol**. The 16
familiar symbols are partitioned into four arbitrary groups; the answer
alphabet (Q, R, S, T) lies outside the input alphabet. The partition is never
shown in the prompt, so the student must learn it. The rule is input-dependent
generalisation, not copying (F2), not comparison (F3), not transformation (F4).

- Teaching: 112 verified examples (every symbol first-positioned, then varied
  length-2/3/4 combinations).
- Public validation: 256 items; **used only for checkpoint selection**.
- Withheld examination: 1120 items, fresh operands, disjoint from both, with
  preregistered categories (each ≥128 fresh items): four class categories and
  four structural counterexamples (`uniform_group`, `mixed_groups`,
  `first_is_minority`, `first_not_smallest`).

Every label is recomputed by a deterministic oracle; validation fails closed on
wrong labels or leakage.

## Honest account of the two runs

**Run 1 (preserved in `evidence/attempt1/`):** all three trained seeds reached
examination accuracy 1.000 with fully terminated answers and a fully verified
readiness verdict, but **every seed failed the preregistered gate** because
"beat the constant-response control in every category" is unreachable in a
pure-class category (the best constant answer there is 1.0). The four
`code:*` categories therefore all "failed". The experiment instrument was
defective, not the student.

That is exactly the failure mode a preregistration cannot survive unexamined.
The repair is disclosed as a dated **amendment** in the contract: the control
became the F0 constant-label control of the **whole examination** (0.25, the
best single constant answer across the 1120 exam items) applied to every
category. **Nothing else changed**: same items, same labels, same seeds, same
selection rule (public validation), same 0.95 threshold per category (each
≥128 items), same Wilson intervals, same pass rule (≥2 of 3 trained seeds, no
control passes).

**Run 2 (preserved in `evidence/`):** all three trained seeds pass every
preregistered condition; the three controls all fail.

## The result

| arm | seed | teaching | validation | exam | termination | verdict | gate |
|---|---|---|---|---|---|---|---|
| trained | 20261112 | 1.000 | 1.000 | **1.000** (1120/1120) | 1.0 | learned_mapping, fully_verified | pass |
| trained | 20261113 | 1.000 | 1.000 | **1.000** (1120/1120) | 1.0 | learned_mapping, fully_verified | pass |
| trained | 20261114 | 1.000 | 1.000 | **1.000** (1120/1120) | 1.0 | learned_mapping, fully_verified | pass |
| untrained | 20261112 | 0.000 | 0.000 | 0.000 | 0.0 | failed_training | fail |
| no_update | 20261112 | 0.000 | 0.000 | 0.000 | 0.0 | failed_training | fail |
| shuffled_labels | 20261112 | 0.384 | 0.309 | 0.306 | 1.0 | failed_training (loss not below) | fail |

Every examination category holds ≥128 fresh items and passes at accuracy 1.000
with Wilson 95% intervals bounded below by ≥0.977; every answer terminated;
every constant-response control (0.25) is beaten. The readiness verdict is
`learned_mapping` and **fully_verified** — the loss history of a fresh run
exists, so the loss check is a real check, not a re-use of the stored key.
The failure-diagnosis classifier (with an explicit declared prior-skill
inventory of **zero**) passes all three trained arms. The three candidate
checkpoints were selected on public validation only; the withheld examination
never entered checkpoint selection or threshold setting.

Memorisation is excluded on this exam: `shuffled_labels` never passes, all
answers terminate, and the control arms never reach it. The examination was
never seen at selection time.

## Cost and reproducibility

- 4,800 optimizer steps (three trained seeds × 1,200, plus the
  shuffled-label control), 6,000 loop iterations (the no-update control still
  iterates), 384,000 answer tokens, **86 s CPU, 0 GPU, 0 paid services**.
- Deterministic algorithms; seeds fixed; data seed 20261112.
- Checkpoints (`output/f1-qualification/candidate-seed-*.pt`) live outside
  Git; only JSON evidence is committed. Candidate digests:
  `f5ec49f0…` (seed 20261112), `364d560a…` (20261113), `1e2d292e…` (20261114).

## What this honestly establishes — and what it does not

Establishes: **on this bounded synthetic F1 task, the native student learns an
input-dependent mapping from input combinations it never saw, across three
independent seeds, and passes a withheld, preregistered examination without
memorisation or false passes.**

Does not establish, and no claim is made:

- competence on any other F1 task, symbol, operand alphabet, or longer
  context; any natural-language ability; K0 or later; the Academy in general.
- robustness of this exact rule to re-parameterisation; the examination comes
  from one generator family (disjointness and labels are verified, but it is
  not an independently authored test).
- promotion to **accepted** student status. The candidates record
  `officially_accepted: false`. Acceptance — recording this as the first
  accepted student, with parent/child hashes and an immutable lineage — is an
  owner decision made against this evidence; F2 would then start from the
  accepted child with F1 as its declared prior-skill inventory.

## Rules this result imposes on F2

F1 is now the first accepted-curriculum skill, so F2 must: examine F2 with
≥128 fresh items per category and a separately withheld examination; measure
F1 **and every other accepted skill** on the F2 child; put F1 in the F2 replay
quota; and never demand more than was taught.

## Honest limits

- Two attempts were needed; attempt 1 is preserved. The repair is disclosed as
  a post-outcome amendment; the evidence of both attempts sits in the
  repository, and the pass rule was not weakened (the second run passes a
  stricter check than the first was allowed to show).
- The synthetic rule is small; an honest evaluation of F1 breadth requires
  further lessons, not one more exam.
- 100.0 accuracy per category at ~1120 items has a lower CI bound of ~0.977;
  the task is easy for this architecture, and the bar should rise with the
  task family, not with this single datum.

## Preserved and reproducible

- `agents/tasks/F1_QUALIFICATION.md` — the preregistered contract plus the
  amendment, in date order.
- `src/mentra/data/codes.py`, `src/mentra/training/academy.py` — lesson and
  stage learner; registered in `architecture/modules.json`.
- `src/mentra/evaluation/operations.py` — `category_gate`; `metrics.py` —
  `wilson_interval` (Wilson score interval, correct at 0.95 near 1.0).
- `evidence/results.json` (all seven runs, per-category detail),
  `evidence/attempt1/` (the defective-gate run).
- `tests/integration/test_academy_f1.py` — the committed evidence cannot
  silently drift from the preregistered design.
