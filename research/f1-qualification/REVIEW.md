# F1 qualification (N1) — the native student learns an input-dependent rule across three independent seeds

Date: 2026-11-12. Base: `main` @ `753d684` (Issue #77 merged). Branch:
`research/f1-qualification`. Contract:
[`agents/tasks/F1_QUALIFICATION.md`](../../agents/tasks/F1_QUALIFICATION.md)
(amendments 1–6, in date order).

**Gate:** this qualifies the **F1 stage only** on the bounded synthetic task
below, in two independent examinations. No checkpoint is promoted and
`officially_accepted` stays false until the owner decides.

## Why this is the next step

F0 (PR #74) proved the harness on one diagnostic mapping. The failure
diagnosis showed the relation protocols failed on measurement artefacts plus
one real forgetting effect, and preregistered F1 with a scale-adequate,
independently withheld examination.

## The task

`CODE <operand>=` asks for the **code of the operand's first symbol**. The 16
familiar symbols are partitioned into four arbitrary groups; the answer
alphabet (Q, R, S, T) lies outside the input alphabet. The partition is never
shown; the student must learn it. Not copying (F2), not comparison (F3), not
transformation (F4).

- Teaching: 112 verified examples (every symbol first-positioned, then varied
  length-2/3/4 combinations).
- Public validation: 256 items; **selection only**.
- Withheld development examination: 1120 items, fresh operands, disjoint, in
  preregistered categories (≥128 fresh items each): four class categories
  (280 each) and four structural counterexamples (`uniform_group` 160,
  `mixed_groups` 960, `first_is_minority` 579, `first_not_smallest` 794 —
  categories overlap on this exam).
- **Fresh independent confirmation examination:** 1120 items, seed 20261115,
  generated and frozen (`research/f1-confirmation/`) **before** any candidate
  was scored on it; verified disjoint from every development prompt, oracle
  verified, every category ≥128 fresh items. This is the acceptance gate,
  not the development exam.

## Honest account of the runs (all preserved)

**Run 1** (`evidence/attempt1/`): all three trained seeds reached 1.000 with
terminated answers and fully verified verdicts, but **failed** the gate —
"beat the constant-response control in every category" is unreachable in a
pure-class category (best constant answer there is 1.0). Instrument defect,
not a student failure. Repaired by disclosed dated amendment (control → F0
whole-examination constant-label control, 0.25).

**Run 2** (`evidence/amended-run2-*`, pre-review): all three seeds pass. The
owner review of PR #79 then found three fail-open defects in the
qualification machinery (qualification predicate ignored the control arms;
missing comparator could pass a category; saved `best_val_loss=0.0`; plus the
unsafe F2 parent path). All repaired in commit `3e000f8`.

**Run 3** (current `evidence/protocol.json` + `results.json`, commit
`406bb27`): clean re-run of the amended development protocol after the
repairs. All three preregistered seeds pass every preregistered condition; no
control passes; `qualification_decision` recorded explicitly. **Weights are
bit-identical to run 2** (verified: initial/final weight fingerprints match
exactly; pinned by `tests/integration/test_academy_f1.py`); checkpoint bytes
differ because they now carry the measured `best_val_loss` (selected
validation loss 0.00044/0.00047/0.00045) instead of the forced 0.0, and the
gate carries `require_control`/`control_missing`. A further clean-directory
reproduction gave identical weight digests and the same decision.

**Run 4** (`research/f1-confirmation/evidence/results.json`): the frozen
independent confirmation. The three development candidates (byte-verified to
match the development evidence) scored **1120/1120 (1.000)** on the fresh
examination once each — **after** the protocol was frozen and committed; all
answers terminated; `learned_mapping`, fully verified; zero failed
categories; every constant-response control (0.25) beaten; Wilson 95% lower
bound ≥0.977 everywhere. All three controls fail (untrained 0.000, no-update
0.000, shuffled-labels 0.304). Confirmation `qualified: true`,
`controls_passed: []`.

| arm | development exam | confirmation exam | termination | verdict | gate |
|---|---|---|---|---|---|
| trained 20261112 | 1.000 (1120/1120) | **1.000 (1120/1120)** | 1.0 | learned_mapping, fully_verified | pass |
| trained 20261113 | 1.000 | **1.000** | 1.0 | learned_mapping, fully_verified | pass |
| trained 20261114 | 1.000 | **1.000** | 1.0 | learned_mapping, fully_verified | pass |
| untrained | 0.000 | 0.000 | 0.0 | failed_training | fail |
| no_update | 0.000 | 0.000 | 0.0 | failed_training | fail |
| shuffled_labels | 0.306 | 0.304 | 1.0 | failed_training | fail |

## Cost and reproducibility

- Development re-run: 4,800 optimizer steps (1,200 × 4 arms), 6,000 loop
  iterations, 384,000 answer tokens, ~82 s CPU, 0 GPU, 0 paid services.
  Confirmation scoring: 0 optimizer steps, ~5 s CPU, 0 GPU, 0 paid services.
- Deterministic algorithms; fixed seeds; data seed 20261112; confirmation
  seed 20261115. Candidate checkpoints (`output/f1-qualification/`) stay
  outside Git; only JSON evidence is committed. Candidate digests:
  `1b009e21…` (20261112), `aa559043…` (20261113), `04b9fce3…` (20261114).
- `tests/integration/test_academy_f1.py` pins the committed evidence to the
  preregistered design and the preserved historical runs;
  `research/f1-qualification/lineage_check.py` re-derives the full lineage
  (file digests, schema, config, weight fingerprints, seed-reproduced initial
  weights, data digests, saved `best_val_loss` agreement, `parent_sha256 is
  None`) — 108/108 checks pass.

## What this honestly establishes — and what it does not

Establishes: **on this bounded synthetic F1 task, the native student learns
an input-dependent mapping over unseen operand combinations across three
independent seeds, passes a withheld preregistered development examination
and a separate frozen independent confirmation examination, without
memorisation or false passes.**

Does not establish, and no claim is made:

- competence on other F1 tasks, symbol alphabets, context lengths or natural
  language; any K0 or later ability; the Academy in general; any efficiency
  or transfer claim.
- that the checkpoint may be served or that Academy graduation has occurred.
  The candidates record `officially_accepted: false`. Acceptance — recording
  the first accepted student checkpoint with an immutable parent/child
  lineage, and making F1 the declared prior-skill inventory of F2 — is an
  owner decision against this evidence.
- the confirmation examination is from the same generator family (disjoint by
  construction, oracle-verified) though produced by an independent seed after
  the development protocol was frozen; it is not an independently authored
  test.
- 1.000/1120 has a Wilson 95% lower bound ≈0.977; the task is easy for this
  architecture and the bar should rise as the task family grows.

## What remains for official F1 acceptance

1. Owner review and merge of this PR (PR #79; Issue #77 / PR #78 is merged).
2. Owner decision to **accept the F1 checkpoint** as the first accepted
   student: record the immutable lineage (parent = none; child = the accepted
   F1 checkpoint, e.g. seed 20261112 by the owner's choice),
   `officially_accepted: true`, and make F1 the declared prior-skill
   inventory for F2. Nothing else authorises F2 to begin.
3. F2 then starts from the accepted child with F1 replayed and F1 retention
   measured on the F2 child.
