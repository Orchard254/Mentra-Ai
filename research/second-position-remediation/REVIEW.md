# Bounded second-position remediation — learning report (GATE FAILED)

Date: 2026-11-12. Base: `main` @ `03a1f26` (post PR #69). Branch
`research/second-position-remediation`; protocol:
[`agents/tasks/POSITION2_REMEDIATION.md`](../../agents/tasks/POSITION2_REMEDIATION.md)
(ordering defect recorded there and in the prior task's note).
Goal step: continue the preserved student with the corrected comparison
exercises, one bounded lesson, preserving prior skills.

## Verdict: new-skill mastered, combined gate FAILED — not accepted

- New skill (position2, corrected contrasts): **1.0 at every check from step
  100 through the 1000-step cap**; all four contexts 16/16 at selection.
- Retention at the selected candidate: engine 1.0, copy_symbol 1.0,
  copy_sequence 0.9922, symbol 1.0, **position1 0.9844** — position1
  `target_with_other_negative` dropped to **15/16** (< 0.95 weakest-context
  bar). The boundary rule (≥ boundary − 5 points; boundary was 1.0) still
  passes at 0.9844 ≥ 0.95.
- Per the frozen protocol the combined gate result is **`public_validation_pass =
  false`**; the candidate is NOT accepted, continuation-comparison arms were
  NOT authorized and were NOT run, and the failure path is preserved.
- Candidate `output/second-position-remediation/position2-candidate.pt`
  SHA256 `09415051f701779529c4bd87acfa597fd357b94d222753af199382a5f6fac3a2`
  (UNACCEPTED); parent `output/first-position-remediation/position1-candidate.pt`
  (PR#69 remediated head, SHA256 `c2acdbad…`) untouched; both preserved.

## Negative transfer revealed by this baseline (recorded, not corrected)

Scores below are for the position1-remediated parent BEFORE this lesson
(first column) and for the second-position-remediated candidate AFTER it
(second column). The original restored pre-remediation values are included
for reference.

| Stage | pre-#69 (original) | post-#69 head | post-position2 lesson | gate |
|---|---|---|---|---|
| engine | 1.0 | 1.0 | 1.0 | pass |
| copy_symbol | 1.0 | 1.0 | 1.0 | pass |
| copy_sequence | 1.0 | 1.0 (retained 0.9844–1.0 in training) | 0.9922 | pass |
| symbol | 1.0 | 1.0 | 1.0 | pass |
| position1 | 0.8125 | **1.0** | **0.9844** | 1.0 → fail (15/16 context) |
| combine | 1.0 | 0.875 | **0.125** | fail |
| position2 | 0.9219 (off_target 11/16, tgt_only 16/16) | 0.7656 (off_target 9/16, tgt_only 10/16) | **1.0 (all contexts 16/16)** | new-skill mastered |
| position3 | 0.8125 | 0.7188 (off_target 5/16, tgt_only 10/16) | **0.6562** | fail |
| same (fresh) | 0.9922 | 0.8281 (first 15/16, middle 6/16, last 13/16, all 15/16) | **0.7344** | fail |
| legacy same (reference) | 0.9844 | 0.8203 | not re-scored after #2 | reference |

Interpretation limits: combine/position3/same were already failing after
PR #69's head (they were never boundary-protected by #69's previous={engine,
copy_symbol, copy_sequence, symbol} retention set). Each assignment of
replay budget toward foundations did not defend the trained comparison-path
skills at all, and their collapse persisted/compounded: comparison-breadth
in this native student is far more fragile than the public validation
accuracy of the trained lessons suggests.

## What actually happened

- Context breakdown after PR #69's head: position2 9/16 off_target positives
  (the shortcut-resistant group), position3 5/16 off_target positives, fresh-SAME
  6/16 middle-only negatives. The #69 head had already lost broad comparison
  ability; this lesson then took POS2 contexts to 16/16 under a very sharp
  fit (selected train loss → 0.0000) and flipped one POS1
  target_with_other negative (16/16 → 15/16), failing the weakest-context
  retention bar by exactly one example.
- Two distinct complete approaches to the same goal (teach selective
  position comparison with a narrow replay allocation) have now endangered
  or erased previously trained comparison ability. Per program rules this
  demands a **design review** before another remedial attempt, not another
  quota tweak (any tweak would be adaptively fitted to observed failures).

## Candidate defects / flaws found (and disclosed)

1. Boundary-protection set in PR #69 covered only engine/copy_symbol/
   copy_sequence/symbol — combine, position2/3 and whole-SAME were valid
   previously trained lessons and were left unprotected; collapse resulted.
2. This task's runner repeated the combine-before-positions ordering error,
   corrected before training; scoring bytes identical, report order
   corrected, disclosed in POSITION2_REMEDIATION.md.
3. Retention protection for comparison-path skills never existed anywhere in
   this lineage — discovered now, not hidden.

## Costs (this lesson; parent at 03a1f26)

selected_step=1000 (cap), steps=1000, new=16,000, replay=16,000,
answer tokens **67,892** (report.json), fit-loop 24.7s CPU2threads;
wall ~30s. Verification & baseline: negligible CPU. No money spent.

## Exact commands

```text
python research/reliability/verify_handoff.py --checkpoint output/imported/same-candidate.pt
python -m pytest -q                     # 65 pass at base
python research/second-position-remediation/run.py --mode baseline
python research/second-position-remediation/run.py --mode remediate
```

(Collateral observation command in REVIEW transcript; no checkpoint was
created or selected by it.)

Environment: Python 3.14.7, torch 2.15.0+cpu, CPU-only, deterministic,
2 threads. Local trusted-runtime run; GitHub Actions unavailable.

## Rollback options for the owner (nothing auto-applied)

A. Keep position2-candidate as a FAILED diagnostic, head = PR#69 head
   (position1 passes; POS2 remediated but POS1 retention one example short;
   comparison-breadth damaged). Recommended reading of this evidence: do
   NOT chain further lessons until Design review decides.
B. Roll lineage back to the ORIGINAL imported parent and re-pre-register a
   position-first curriculum that replay-protects ALL previously trained
   comparison skills. Larger cost, cleaner protection.
C. Abandon position-breadth here and record a design review (two distinct
   approaches have failed to keep comparison-breadth while learning one
   position) with alternatives and equal costs before any third attempt.

Confirmation exam remains unopened; no accepted checkpoint anywhere; no
claims of generalization beyond what is tabulated here.
