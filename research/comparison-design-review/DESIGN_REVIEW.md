# Design review: two approaches failed comparison breadth; pause required

Date: 2026-11-12. Baseline HEAD `03a1f26` (post PR #69). This is the required
design review recorded per program rule after two distinct complete
approaches to the same hypothesis produced failure. **No training run has
been executed for this review. Nothing is promoted.** The owner decides the
next step; any retry is frozen only as a NEW protocol after that decision.

## What the two approaches were, and measured truth

**Approach 1 — foundations-heavy targeted replay for POS1 (PR #69, merged).**
Replay slots 16: engine 2, copy_symbol 2, copy_sequence 6, symbol 6. The
lesson PASSED its new-skill gate (64/64, all contexts 16/16, ~300 steps) with
foundation prior skills retained at 1.0. It **silently destroyed already-trained
comparison ability**, which was outside the boundary: after the lesson,
combine 1.0→0.875, POS2 0.9219→0.7656, POS3 →0.7188, fresh SAME 0.9922→0.8281,
legacy-same 0.9844→0.8203 (middle-only 6/16). Root cause: the boundary and
replay protected ONLY foundation skills; previously trained comparison-path
lessons were never in any retention set.

**Approach 2 — same allocation style for POS2 (PR #70, unmerged, failed).**
Replay slots 16: engine 1, copy_symbol 1, copy_sequence 2, symbol 4, position1 8.
New skill PASSED 16/16 everywhere from step 100. Combined gate FAILED on
POS1 weakest context (`target_with_other_negative` 15/16). Collateral while
fitting sharply (selected train loss → 0.0): combine 0.875→0.125,
POS3 0.7188→0.6562, fresh SAME 0.8281→0.7344. Same root cause compounded.

## Diagnosed failure mechanism (both approaches)

Not model-architecture, not data correctness, not the wording of lessons:
**replay allocation protected only foundation skills; comparison-path lessons
(combine, position2, position3, whole SAME) were excluded from every retention
boundary and every replay slot.** A sharp fit to the taught distribution then
ablates out-of-distribution comparison ability. The correct diagnostic is also
consistent with the two-run uniform vs targeted comparison in PR #69 (replay
allocation meaningfully moves retention/acquisition outcomes) and with
historical shortcut-compatible POS data (98.4%) versus corrected contrasts
(11–20/32 off_target positives when lessons were under-allocated).

## Candidate next steps, equalized on inputs and cost

Common to every option (no exceptions): identical corrected data
(`datasets/academy/remediation/`, 2,030 verified rows); unchanged architecture;
confirmation reservation closed; new-skill gates unchanged (per-class +
per-context/subgroup ≥0.95, weakest-group selection); boundary rule applied to
**all** previously trained lessons, not only foundations.

| Option | Lineage | Expected steps | Expected tokens | Attribution | Risk |
|---|---|---|---|---|---|
| **A. Roll back** to verified original parent `7cebe66f…`; full ladder under protective protocol | clean lineage rebuilt | ≈300+1,000+1,000+1,000+1,000 ≈ 4,300 | ≈290k | clean single-variable experiment | costs re-learning POS1 (~300 steps) |
| **B. Continue from PR#69 head**; protective protocol for POS2→POS3→combine→SAME | dirty head retained | ≈4,000 (POS2 rescue heavier) | ≈270k | confounded; head already damaged (combine 0.875) | same damage mechanics likely to re-surface; POS1 retention risk |
| **C. Mechanisms only (early stop / lower LR / fixed quotas each stage incl. all prior skills)** | either lineage | ≈4,300 | ≈290k | confounds lesson content with optimizer changes | unmeasured interaction; not a standalone gate |
| **D. Stop comparison remediation; accept evidence as terminal negative result** | preserved as PRs #69/#70 | 0 | 0 | n/a | goal stranded unachieved |
| **E. Retry lottery / looser weakest-context bar** | any | — | — | — | **rejected**: tuning the gate = cheating |

Option A is the only path with clean attribution AND an honest foundation; it
is marginally more expensive than B but far less likely to compound documented
damage. Option C belongs as the *implementation detail* of A or B, not as a
separate experiment. Option B saves ≈300 steps but compounds an already-damaged
lineage with mixed-variable evidence and no credible promoted checkpoint.

Recommended next step (owner decides): **Option A.** Freeze a NEW pre-registered
protocol *only after the owner confirms the option*, containing: rollback
(input parent hash `7cebe66f…`), lineage order engine→…→symbol→POS1→POS2→POS3→combine→same,
replay quotas that include **all** previously trained lessons (foundations AND
comparison-path), boundary ≥0.95 & ≤5-point drop applied to every previous stage
and not only foundations, max 1,000 steps per stage, ≤5 stage budget, identical
corrected data, identical gates, explicit independent review + untouched
confirmation gate before ANY promotion.

## Why this is not just "do Option 1 slower/bigger"

Two distinct complete approaches failed to preserve comparison breadth;
cross-seed comparison showed allocation — not data shortage — moves outcomes.
Continuing to retry with any unreviewed change would violate the program rule
against unbounded retries. The review above is the frozen pause the rules
require; training remains OFF until Option A/B/C/D is chosen by the owner and
a new protocol is frozen.

## Integrity notes

- Reserved confirmation examples: never opened, never reconstructed, never counted
  in any metric. Nothing above uses them.
- No accepted checkpoint; candidates from PR #69 (accepted=false) and PR #70
  (failed gate) are preserved outside Git.
- Evidence files: `research/first-position-remediation/`,
  `research/second-position-remediation/` — this review references them; no
  numbers here are re-measured or retyped from anywhere else.
- Tests: 65/65 pass at HEAD; this file changes no source. Local trusted-runtime
  execution; hosted Actions unavailable (credits).
- This review is an implementation-agent review, not independent review.
  Independent qualifications remain outstanding and are required before any
  acceptance/promotion decision.
