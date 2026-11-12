# Bounded second-position remediation — frozen protocol

Base: `main` @ `03a1f26` (post-#69). Owner instruction 2026-11-12: after
PR #69 merged, proceed to the next critical thing. Curriculum order places
position2 next: prerequisites before it (engine → copy_symbol →
copy_sequence → symbol → position1) all pass on the current student;
position2 fails its corrected baseline (0.921875, off_target positives
11/16) on the restored-checkpoint lineage, and remains the earliest
failing prerequisite.

## Verified inputs

- Parent (current lineage head, UNACCEPTED):
  `output/first-position-remediation/position1-candidate.pt`
  SHA256 `c2acdbadc00da2fe6ab76e6eba36fbb0112009b30c021fbcb74bf6bd8ad93f84`
  weights fingerprint `24572cfd24e4e7c4e6d3522189e16d8889e83d04573f9d0abac6fd31a8467031`
  (final fingerprint of the position1-remediated model from PR #69).
  The original restored student remains preserved untouched at
  `output/imported/same-candidate.pt` (#69 evidence).
- Data: `datasets/academy/remediation/` (unchanged, verify_handoff clean
  as of PR #68). Reserved confirmation examples absent; never opened.

## Baseline and gating

Score the parent with `score_operations` on, in lineage order:
`engine (3), copy_symbol (16), copy_sequence (128), symbol (256), position1 (64),
position2 (64), position3 (64), combine (8), same (128)`, plus
`legacy-SAME` as historical reference. No fitting from baseline; parent untouched.

**Ordering defect corrected before execution:** the first baseline run of this
protocol iterated with combine listed before the position stages (the same
mis-order found and documented in REMEDIATION.md last round). Scoring bytes are
identical under both orders; the only change is the enumeration order used for
the failing-in-order report. The true lineage order is used here and below.
The baseline report (`baseline.json`) is preserved unchanged; the ordering
defect is recorded here rather than by rewriting evidence.

**Negative transfer recorded (from the position1 remediation, PR #69):**
combine fell 1.0 → 0.875, position2 0.9219 → 0.7656, position3 0.8125 → 0.7188,
and fresh same 0.9922 → 0.8281. None of these stages are prior skills of
position1, so #69's boundary rule did not protect them. This is a gate-design
gap in PR #69 and is reported, not corrected retroactively.

Earliest failing prerequisite under the corrected lineage order is position2
(all earlier stages, including position1, pass). If any earlier stage fails,
STOP and report — do not remediate two things at once. One bounded lesson:

- Parent: verified position1-remediation candidate. Native weights continue;
  no re-initialization; explicit optimizer reset; answer-only loss; newline
  greedy decoding at evaluation.
- `fit_lesson`: batch 32 = 16 balanced new + 16 replay slots; AdamW .001;
  CPU 2 threads; ≤1000 steps; public checks every 100; weakest-group
  selection; stop at first fully passing check; seed 20261113.
- Targeted replay quotas (declared, not claimed optimal): engine 1,
  copy_symbol 1, copy_sequence 2, symbol 4, position1 8 (=16).
- Gates: `qualifies(position2)` (per class AND all four position contexts,
  ≥0.95) **and** every retained prior skill ≥ its qualified threshold with
  ≤5 percentage-point loss vs this run's baseline (boundary).
- Failure stops the sequence; last passing parent preserved; blockers and
  failures reported, not relaxed.

## Continuation comparison (only if the gate passes)

Same lesson, same parent/data/budget, seeds {80, 81, 82} (continuation
seeds per earlier protocol): arm (a) UNIFORM 16 replay slots, arm (b) the
targeted quotas above. Matched everything else. Report steps, new/replay
presentations, answer tokens, time, per-class/context acquisition and
retention. No general efficiency claim.

## Limits

Public adaptive validation repeatedly queried for selection; reserved
confirmation unopened; no accepted candidates; nothing else in the lineage
changes. Checkpoints stay outside Git. Hosted CI unavailable — local
trusted-runtime execution with exact commands/codes substitute, labeled
as such. Rollback = discard candidate; parent remains verified intact.
