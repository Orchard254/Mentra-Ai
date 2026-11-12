# Bounded first-position remediation — learning report

Date: 2026-11-12. Base: `main` @ `8ffa6c0` (PR #68); branch
`research/first-position-remediation`; protocol:
[`agents/tasks/REMEDIATION.md`](../../agents/tasks/REMEDIATION.md).
Owner handoff: verify the restored preserved student, establish corrected
baselines, then **one** bounded remedial lesson for the earliest failing
prerequisite, preserving prior skills; reserved confirmation examples
unopened throughout. This pass changes training state only in the preserved
lineage's first-position skill; nothing is accepted or graduated.

## 1. Verification of restored assets (before any training)

- Public data: `research/reliability/verify_handoff.py` →
  `{"public_files_verified": 17, "rows_verified": 2030,
  "reserved_confirmation_examples_included": false,
  "training_performed": false}` ✓
- Checkpoint `output/imported/same-candidate.pt`
  (SHA256 `7cebe66f4bba554386543add6908d1e276472049c90ebafa71685ef029ccbaf6`,
  weights fingerprint `16df3549…`, 118,528 params, strict load) ✓
- Fresh isolated-process restoration check:
  `python -I research/reliability/check_recovery.py --checkpoint output/imported/same-candidate.pt --reference research/reliability/prediction-reference.json --output output/recovery-local.json`
  → `{"predictions_equal": true, "prediction_count": 8, "fresh_process": true,
  "accuracy_claim": false}` ✓ (agreement establishes restoration, not intelligence)
  `output/recovery-local.json` is copied here as `recovery-local.json`.
- `mentra doctor` pass; `pytest -q` **65 passed** on the exact source used
  (main @ 8ffa6c0); no `src/` changes were needed or made; local trusted-runtime
  execution substitutes for exhausted GitHub Actions credits.

## 2. Corrected baseline (unmodified parent; observation, no fitting)

| Stage | Accuracy | Per-class (0/1) | Contexts / subgroups | qualifies |
|---|---|---|---|---|
| engine | 1.0 | 3/3 ✓ | — | pass |
| copy_symbol | 1.0 | 16/16 ✓ | — | pass |
| copy_sequence | 1.0 | 128/128 ✓ | — | pass |
| symbol reproduction | 1.0 | 240/240, 16/16 | — | pass |
| combine reproduction | 1.0 | 7/7, 1/1 | — | pass |
| position1 | 0.8125 | 31/32, 21/32 | target_only 16/16, identical 16/16, target_with_other 15/16, **off_target 5/16** | **FAIL** |
| position2 | 0.921875 | 32/32, 27/32 | off_target 11/16, identical 16/16, target_with_other 16/16, target_only 16/16 | **FAIL** |
| position3 | 0.8125 | 32/32, 20/32 | off_target **4/16**, identical 16/16, both negatives 16/16 | **FAIL** |
| same (fresh hard negatives) | 0.9922 | 63/64, 64/64 | 3:first **15/16**, 3:middle/last/all 16/16 | **FAIL** |
| legacy-same (reference only) | 0.984375 | — | 3:first **14/16** (old 126/128 reproduced exactly) | reference |

Failure signature is uniform: the student gets identical pairs and
target-position negative cases right, and under-predicts "1" on
off-target positives — whole-string equality behavior, not position-selective
comparison. Earliest failing prerequisite in lineage order = **position1**.

## 3. Bounded remedial lesson (one; executed once)

Protocol (frozen before execution; see REMEDIATION.md): parent = verified
preserved candidate (untouched), 16 new + 16 targeted replay slots per step
(engine 2, copy_symbol 2, copy_sequence 6, symbol 6), balanced binary sampling,
AdamW .001, batch 32, CPU 2 threads, ≤1000 steps, public checks every 100,
weakest-group selection with per-class/context thresholds ≥0.95 plus
≤5-point retention drop, seed 20261112, optimizer reset declared.
An ordering defect in the first baseline iteration order (combine listed
before the position stages) was found and corrected in the pre-registration
note; combine scored 8/8, so the earliest-failing decision is unchanged.

**Result — PASS at selected step 300:**

- validation 64/64 (1.0); per-class 32/32 + 32/32; contexts 16/16 in **all
  four** categories (identical, off_target, target_only, target_with_other).
- retention after lesson: engine 1.0, copy_symbol 1.0, copy_sequence 1.0,
  symbol 1.0 (boundary rule satisfied; symbol went 0.9844 → 1.0).
- Cost: 300 optimizer steps, 4,800 new + 4,800 replay presentations,
  22,712 answer tokens, fit-loop 6.8 s.
- Initial weights fingerprint = parent `16df3549…` (unchanged lineage); final
  `24572cfd…`; 28/28 parameter tensors updated; changed tensors genuine.
- Candidate `output/first-position-remediation/position1-candidate.pt`
  SHA256 `c2acdbadc00da2fe6ab76e6eba36fbb0112009b30c021fbcb74bf6bd8ad93f84`
  — **UNACCEPTED**; parent untouched; both preserved.

## 4. Uniform vs targeted replay — 3 declared continuation seeds (pre-registered Step 4)

Identical remedial lesson, identical verified parent, matched budgets/data,
only the 16 replay slots and seed vary (seeds 80/81/82):

| Arm · seed | outcome | selected step | steps | new | replay | answer tokens | retention at selection |
|---|---|---|---|---|---|---|---|
| uniform16 · 80 | PASS | 100 | 100 | 1,600 | 1,600 | 7,204 | engine 1.0, copy 1.0, copyseq 1.0, symbol 1.0 |
| uniform16 · 81 | **FAIL** | 400 | 1000 (cap) | 16,000 | 16,000 | 71,639 | engine 1.0, copy 1.0, copyseq 0.9844, symbol 0.9844 |
| uniform16 · 82 | **FAIL** | 100 | 1000 (cap) | 16,000 | 16,000 | 71,866 | engine 1.0, copy 1.0, copyseq 0.9766, symbol 0.9961 |
| targeted16 · 80 | PASS | 100 | 100 | 1,600 | 1,600 | 7,568 | engine 1.0, copy 1.0, copyseq 1.0, symbol 0.9844 |
| targeted16 · 81 | PASS | 100 | 100 | 1,600 | 1,600 | 7,556 | engine 1.0, copy 1.0, copyseq 0.9844, symbol 1.0 |
| targeted16 · 82 | PASS | 200 | 200 | 3,200 | 3,200 | 15,133 | engine 1.0, copy 1.0, copyseq 0.9922, symbol 1.0 |

Uniform arms never qualified in seeds 81/82 (both stuck at 63/64 — one
validation error short of 16/16 per class at every check; both ran to the
1,000-step cap). Targeted arms passed 3/3 (100/100/200 steps; ~4.0× fewer
optimizer steps and ~4.8× fewer answer tokens than uniform16 across matched
seeds). Scope: one stage, one lesson direction, three seeds, public adaptive
validation repeatedly queried for selection, replay quotas designed with
hindsight from PR66/67 allocations. This is a conditional, pre-registered
paired comparison — not an all-in efficiency proof, not statistical
superiority, not evidence for other stages. Combined with PR66's
position2 result (targeted16 @500 vs uniform16 @700 steps), the direction is
consistent for this student and data.

## 5. What this did NOT establish (failures and gaps, preserved)

- Position2 (0.9219) and Position3 (0.8125) still fail their corrected
  baselines; combine-reproduce and fresh-SAME still fail `qualifies()`
  (fresh-SAME first cohort 15/16). **Not remediated in this task; do not
  report them as improved.**
- The remedial candidate and every continuation candidate remain UNACCEPTED.
  Passing adaptive public checks + tests passing ≠ Academy mastery; the
  reserved confirmation examination remains closed and has never been opened.
- Adaptivity caveat: position1-validation has been queried repeatedly for
  selection during these runs. It is public development data. An
  independently prepared, untouched confirmation exam remains a separate
  unfinished task before any promotion claim.
- One stage only; no claim about position2/3 → combine → fresh-SAME or K0.
- Retention was tested on previously used public validations (with reuse
  disclaimers), not on untouched exams.

## 6. Rollback and preservation

Rollback = discard all candidates, keep the verified parent
`output/imported/same-candidate.pt` (SHA256 recorded above); the parent was
never modified (verified before and after every load). All candidates
(position1-candidate.pt, continuation-*/position1-candidate.pt ×6), the
full baseline/remediation/continuation JSONs and this report are preserved
under `output/first-position-remediation/` (git-ignored); evidence copies
live in this folder. `same-candidate.pt` must be backed up durably by the
user (it is outside Git) — it is the only copy of the preserved trained lineage.

## 7. Exact commands

```text
python research/reliability/verify_handoff.py --checkpoint output/imported/same-candidate.pt
python -I research/reliability/check_recovery.py --checkpoint output/imported/same-candidate.pt --reference research/reliability/prediction-reference.json --output output/recovery-local.json
mentra doctor
python -m pytest -q
python research/first-position-remediation/run.py --mode baseline
python research/first-position-remediation/run.py --mode remediate
python research/first-position-remediation/run.py --mode continuation
```

Environment: Python 3.14.7, torch 2.15.0+cpu, CPU-only, 2 threads,
deterministic algorithms. Source SHA: base `8ffa6c0`; executed code hashed in
the protocol JSONs. Local trusted-runtime execution; GitHub-hosted CI
unavailable (credits); nothing herein substitutes for hosted CI.

## 8. Next required step

Independent review of this remediation and the uniform/targeted comparison;
then either a position2/3 remediation protocol (same discipline) or — only
after an accepted-candidate mechanism exists — the deferred promotion
decision. No claim of general comparison mastery is permitted until fresh
hard-negative SAME and both other position stages also pass on untouched
examination material; first-only negatives must remain an explicit gate in
every future checkpoint selection.
