# Local-agent handoff — Mentra, 2026-11-12

## Immediate goal

Continue the existing neural student using the corrected public comparison data.
First evaluate the restored candidate on the corrected positional contrasts. Then
remediate the earliest actually failing prerequisite in ONE bounded trial, preserving
previous useful skills. Do not assume old high POS scores proved position selection.
Do not advance to JOIN, REVERSE, alphabet case or broad language on that assumption.

## Repository and authority

- Repository: private Orchard254/Mentra-Ai, main. Reliability source baseline:
  39f252d223710c0a3b3c22ae0838976170ba07f9 (PR67). This handoff adds only public
  data, verification and documentation; the baseline neural source is unchanged.
- Inspect the live repository before acting; preserve unrelated dirty work. Work in
  a focused branch. No open PRs existed when this handoff began. Earlier PR59/60
  are now closed; historical reports saying they remain open are dated snapshots.
- Read AGENTS.md and docs/product/LEARNING_CONTRACT.md first, then README,
  architecture/modules.json, docs/architecture/MODULES.md, relevant ADRs and
  research/reliability/REVIEW.md. Review research/retention-allocation/REVIEW.md
  and agents/tasks/RELIABILITY.md for prior evidence and limits.
- One project-owned neural student, continuing the SAME weights. A fresh model
  is allowed only as an explicitly identified control or new lineage, not a
  replacement quietly presented as continued learning. No paid compute authorized.

## Restore the actual student (weights are NOT in Git)

Obtain same-candidate.pt from the owner's saved ChatGPT artifact:
https://chatgpt.com/library?file_id=libfile_39e6293404548191933db0ffc8caabdc&account_id=personal

The owner may need to download that file and place it in your workspace if your
agent cannot access ChatGPT artifacts. Do not substitute a different similarly
named candidate. Suggested local path: output/imported/same-candidate.pt.

- File SHA256:
  7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6
- Named-weight SHA256:
  16df354987af7f9f6bcb605467b50b3c38e2a97c17b228da07f8988da3f317ae
- Model: UTF-8 byte vocabulary256, context32, width64, two layers/four heads,
  118528parameters, tied output embedding. Original model/tokenizer source intact.
- This is the latest trained PR66 SAME candidate. PR67 changed safeguards/data,
  not these weights. It is UNACCEPTED, not a graduated model.
- Actual authenticated restoration to a separate path, both hashes and eight
  response records were verified; reports/reference in research/reliability/.

Verify before training (agent executes these, not the owner):

    python research/reliability/verify_handoff.py --checkpoint output/imported/same-candidate.pt
    python -I research/reliability/check_recovery.py --checkpoint output/imported/same-candidate.pt --reference research/reliability/prediction-reference.json --output output/recovery-local.json

Create the output directory if needed. Recovery predictions deliberately include
known mistakes: agreement checks restoration, not intelligence. Safe loading uses
weights_only=True, strict model state and trusted expected hashes. No random reset.

## Portable public data (now committed)

Use datasets/academy/remediation/manifest.json. No historical output/ folders or
cloud scratch paths need to be recreated for this next task. Source_path fields
are provenance only; filenames in manifest.files are relative to this directory.
Run verify_handoff.py to check every byte/semantic hash, count and target oracle.

- same-train/validation.jsonl:256/128 fresh three-symbol equality exercises,
  balanced labels and first/middle/last/all-different negative cohorts.
- position1/2/3-train/validation.jsonl:128/64 per position. Include identical
  positives, OFF-target-different positives, target-only negatives and target-plus-
  distractor negatives. A whole-string equality shortcut scores only75% on these;
  those data must not be replaced by the old shortcut-compatible POS examples.
- symbol-reproduction.jsonl:256 finite one-character pairs (16same/240different).
  Balance classes when sampling; full-inventory reproduction is not generalization.
- combine-reproduction.jsonl:eight Boolean cases, likewise finite reproduction.
- engine, copy_symbol, copy_sequence train/validation files: previous public
  teaching/retention material. These retain original hashes; copy_sequence has
  512teaching/128validation examples. Previously used validation is not a sealed exam.
- legacy-same-validation.jsonl:historical reference only (old126/128 result).
  It is explicitly NOT new confirmation or a prerequisite mastery certificate.

Fresh operands exclude earlier and reserved pools. The new train/validation pools
are disjoint, including reversed pairs. Audits are in research/reliability/.
Reserved confirmation EXAMPLES are deliberately absent from this handoff. Do not
invent them, reconstruct/open earlier reserved exams, or call public data protected.
Independent confirmation preparation/review is still a separate unfinished task.

Existing load_public_lesson can read same, position1/2/3, symbol and combine files
from this folder using manifest['split_sha256']; historical retention files use
Row records or the unchanged make_lessons() fixtures. Do not run historical
research scripts which expect missing output/ folders as the next training path.

## Known state and honest limits

- Last recorded original public SAME126/128 (98.4375%), but first-only differences
  14/16 (87.5%), below95%. New selection/qualification correctly rejects it.
- Final OLD public COPY and single-symbol equality100%; old position scores98.4%
  do not establish selective comparison because their data allowed a shortcut.
  The corrected contrast baseline must be measured now, before choosing a lesson.
- Targeted replay previously restored public retention: uniform8 failed;
  uniform16 passed position2 at700steps; targeted16 at500 in one continuation seed.
  These are scoped adaptive results, not a proven all-in efficiency advantage.
- PR67's65tests, doctor, Ruff, compilation and build passed on CPU. GitHub Actions
  credits are exhausted: distinguish locally executed checks from hosted CI.
- Qualification requires each binary class, every required SAME negative-position
  subgroup, every POS context and relevant prior skill. Missing validation coverage
  is rejected BEFORE fitting. Ranking uses weakest required metric, then public
  validation answer loss; thresholds are checked separately.
- Normal train_academy_k0 is blocked pending accepted prerequisites. Historical
  academy-train requires --research-only; it remains unaccepted. The low-level
  corpus trainer is research infrastructure, not a curriculum bypass.

## Next bounded work

1. Restore/verify candidate and data; run doctor/tests on the exact local source.
   Record new baseline scores on corrected POS contrasts and fresh SAME by class
   and context. Also record previous COPY, symbol and Boolean checks. No promotion.
2. Choose the earliest genuinely failed prerequisite. Before training, record source,
   parent/data hashes, hypothesis, frozen seed/budget, sampling/replay allocation,
   thresholds and rollback. One example is POS1 ABC ADC=1 versus POS1 ABC DBC=0:
   the student must use the requested position, not whole-string identity.
3. Teach ONE bounded remedial lesson using public TRAIN only. Use explicit optimizer
   reset and checkpoint inheritance, answer-only loss and newline termination.
   A reasonable initial cap is1000steps, batch32, AdamW .001, CPU2threads, with
   documented balanced binary sampling and explicit targeted review. Freeze the
   actual choice before execution; do not silently reuse a prior run's verdict.
4. Require≥95% EVERY required class/context/subgroup. Retain already established
   copying≥95% (engine/single-symbol copying100%) and no more than5percentage-point
   loss at boundaries. Skills failing the corrected baseline need remediation;
   do not relabel them previously mastered. Save failures and last passing parent.
5. After development gates truly pass, compare uniform and targeted replay under
   at least3declared continuation seeds from the SAME verified parent with matched
   budgets/model/data. Report actual steps, new/replay examples, answer tokens,
   total prior costs, time and retention. Different continuation seeds do not mean
   independently initialized/trained full student lineages. Claim only measured scope.
6. Arrange independent review and independently prepared confirmation, evaluated
   once after protocol freeze. Formal acceptance/promotion still needs implementation.
   Do not announce a graduation from tests passing or adaptive public validation.

Do not use legacy train --resume-from for changed lesson data: it intentionally
supports exact same-corpus recovery. Use native model_from_checkpoint and the
lesson-training path, preserving parent/child file and named-weight hashes.

After two complete distinct failed approaches to the same hypothesis, record a
new design review with alternatives. Do not endlessly increase training steps,
tune to exam answers or weaken the tests. Source stays within registered domains,
under400physical lines/file. No model-architecture replacement without ADR/control.

## Runtime and reporting

Previous runner: Python3.12.14, torch2.15.0+cpu, CPU2threads. Owner's machine is an
i7-10510U with16GBRAM; CPU-only work is intended. Agent should create a project
venv and install CPU torch plus .[dev], logging exact versions/differences. No
API key or teacher service is required. Preserve local work and checkpoint backups.

Return one focused PR/report with exact commands, source SHA, test results,
per-class/context acquisition and retention, lineage/data digests, costs, failures
and rollback. Keep checkpoints outside Git and back them up durably. Passing
software tests demonstrates infrastructure correctness, not relationship mastery.
