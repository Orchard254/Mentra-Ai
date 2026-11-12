# Bounded first-position remediation — frozen protocol

Base: `main` @ `8ffa6c0` (PR #68). Owner task 2026-11-12: verify restored
student, measure corrected baselines, then ONE bounded remedial lesson for the
earliest failing prerequisite, preserving prior skills. Checkpoint and public
data restored/verified per `agents/tasks/LOCAL_HANDOFF.md` before this was
written; confirmation reservation remains closed throughout.

## Verified inputs (recorded before any training)

- Parent (preserved, UNACCEPTED whole-string SAME candidate):
  `output/imported/same-candidate.pt`
  SHA256 `7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6`;
  weights fingerprint `16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae`;
  118,528 params; strict load; 8/8 reference records reproduced in a fresh
  isolated process (accuracy not assessed by restoration).
- Data: `datasets/academy/remediation/` (17 files, 2,030 rows, manifest
  `split_sha256` checked by `research/reliability/verify_handoff.py`). No
  reserved confirmation examples exist in this handoff and none will be
  invented or opened.

## Step 1 — Baseline (observation, no fitting)

Score the unmodified parent with `score_operations` on, in curriculum order:
`engine-validation` (3), `copy_symbol-validation` (16),
`copy_sequence-validation` (128), `symbol-reproduction` (256),
`position1-validation` (64), `position2-validation` (64),
`position3-validation` (64), `combine-reproduction` (8), `same-validation`
(128 fresh hard negatives), plus `legacy-same-validation` (128, historical
reference only — never a gate). Record per-class and per-context/per-subgroup
counts, retention of every prior stage, exact commands, hashes and
timestamps. No checkpoint selection is made from these scores; the parent is
not modified.

## Step 2 — Choose the earliest failing prerequisite

Stage order (matches the preserved lineage): engine → copy_symbol →
copy_sequence → symbol → position1 → position2 → position3 → combine → same.
The earliest stage whose parent score fails `qualifies()` is the remedial
target. If it is NOT one of those nine, abort and report. A target that is not
position1 needs its own pre-registered protocol edit in this file before
execution — the frozen quotas below cover all nine.

**Note on the baseline execution:** the first baseline run iterated with a
provisional order that listed combine before the position stages. The combine
reproduction scored 8/8 and every other stage outcome is unchanged, so the
earliest-failing decision (position1) is identical under both orderings. The
baseline evidence file was not rewritten; the ordering defect is recorded here
instead.

## Step 3 — ONE bounded remedial lesson (training defaults frozen now)

- Parent: the verified restored checkpoint. No re-initialization. Native
  `model_from_checkpoint`; explicit optimizer reset declared; answer-only loss;
  newline-terminated greedy decoding at evaluation.
- Trainer: `fit_lesson`, `replay_slots=16` (balanced binary), `balanced_answers=True`,
  batch 32, AdamW lr .001, CPU 2 threads, `max_steps=1000`, public checks every
  100, stop at first fully passing check. Seed `20261112`.
- Replay quotas (declared, not claimed optimal), previous = all earlier stages
  in the order above that exist at the target's position:
  - position1: engine 2, copy_symbol 2, copy_sequence 6, symbol 6 (=16)
  - position2: engine 1, copy_symbol 1, copy_sequence 2, symbol 4, position1 8 (=16)
  - position3: engine 1, copy_symbol 1, copy_sequence 2, symbol 2, position1 4, position2 6 (=16)
  - combine:   engine 1, copy_symbol 1, copy_sequence 2, symbol 2, position1 2, position2 4, position3 4 (=16)
  - same:      engine 1, copy_symbol 1, copy_sequence 2, symbol 2, position1 2, position2 4, position3 2, combine 2 (=16)
  - symbol:    engine 4, copy_symbol 4, copy_sequence 8 (=16)
  - copy_sequence: engine 8, copy_symbol 8 (=8 new slots are all-prior)
  - engine:    no replay (first stage)
- Teacher data: ONLY `datasets/academy/remediation/` TRAIN splits.
- Gates (unchanged from merged code + reliability PR): new-skill
  `qualifies()` (per class, and per required context/subgroup; engine/copy_symbol
  require 1.0; symbol/combine/position use 0.95 classes; position* additionally
  all four contexts; same additionally length-3 first/middle/last/all cohorts),
  every retained prior stage ≥ its qualified threshold, and ≤5 percentage-point
  drop versus the Step-1 baseline at the boundary. Weakest-group ranking
  (`selection_key`) breaks ties on public answer loss only.

## Step 4 — Continuation comparison (only if Step 3 passes)

From the SAME verified parent, matched budget/model/data/new-examples, run the
IDENTICAL remedial lesson under (a) UNIFORM 16 replay slots (control) and
(b) the targeted quotas above, for continuation seeds {80, 81, 82}, max 1000
steps each. Compare (a) vs (b) on new-skill acquisition, per-class/context
gates and retained copying/earlier skills. One additional comparison pair is
bounded; report actual steps, new/replay presentations, answer tokens, time and
retention. Do not claim all-in efficiency, statistical superiority, or Academy
promotion. If Step 3 fails its gate, this step is NOT executed; parent and
failure are preserved and reported.

## Costs, rollback and honesty

Record and report separately: baseline scores; optimizer steps, new/replay
example presentations and answer tokens; fit-loop seconds; parent and child
SHA256 / weights fingerprints; per-stage boundary deltas; every failure; all
checkpoints preserved (never accepted; `officially_accepted=false`).
Rollback = restore the verified parent (`output/imported/same-candidate.pt`)
and discard the candidate; the parent is untouched by the run. Two distinct
complete failed approaches to this hypothesis ⇒ recorded design review, not a
retry. GitHub-hosted CI is out of credit; local trusted-runtime logs with
exact commands, source SHA and exit codes substitute and are labeled as such.
Checkpoints stay outside Git.
