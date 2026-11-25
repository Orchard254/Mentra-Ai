# Matched-cost transfer — RESULT (2026-11-25)

Status: **suggestive, NOT established.** Pre-registered in `TRANSFER_MATCHED_DESIGN_V3.md` and
`TRANSFER_STAGE2_HARNESS_PLAN.md`. Research arms only; no promotion, no ledger write,
`c91a3c2d…` frozen. Gates unchanged.

## Arms (common ancestor `5093732c…`, identical 2800-step three-hop lesson, seed 27182)
| Arm | prior | sealed | held | broken | abstain | twohop | passed |
|---|---|---:|---:|---:|---:|---:|:---:|
| A (useful prior) | `5921b1b0…` (two-hop) | 1.000 | **0.9875** | 1.000 | — | — | **PASS** |
| B (control prior) | `6247f6f6…` (irrelevant, matched cost) | 1.000 | **0.875** | 1.000 | 0.9917 | 1.000 | **FAIL (held≥0.90)** |

Arm B's parent is byte-verified: weights `6247f6f6b36e800e286d1d6fa9403c37c57394f656a71b6852a6fc74dcd0e5f2`,
file SHA `f65c5dee3c9a66b0ebd5db2f035dae93fae8924c3e28a74de2b7207a9acdfea7`, itself parented by
`5093732c…`. Arm A's parent is the accepted two-hop `5921b1b0…`. Both taught under identical gates.
Harness validated by a passing 100-step smoke before the long run (`18d75104`).

## Steps-to-95%-of-final (read-only curve over saved checkpoints, `transfer_curve.py`)
| Arm | 560 | 1120 | 1680 | 2240 | 2800 | first ≥95% of own final |
|---|---:|---:|---:|---:|---:|---|
| A | 0.7875 | 0.9938 | 0.9938 | 0.9938 | 0.9875 | **1120** (bar 0.9381) |
| B | 0.9500 | 0.9563 | 0.8875 | 0.9375 | 0.8750 | 560 (bar 0.8312) |

Arm B reaches its (much lower) relative bar earlier but is unstable and ends below the fixed held
gate; Arm A reaches high held accuracy and keeps it. Absolute held ≥0.95: A from step 1120 onward;
B only at 1120 before decaying. So the two transfer indicators disagree in this single seed: higher
held accuracy favors A (the pre-registered "and/or" is met), relative steps-to-bar favors B because
its bar is far lower. Do not cherry-pick one indicator.

## Verdict
- The held-out generalization difference is large and in the predicted direction
  (0.9875 vs 0.875, ~0.11), consistent with positive transfer from the two-hop skill under matched
  prior cost. This improves on the earlier *unmatched-cost* suggestive result
  (`TRANSFER_STAGE1_RESULT.md`, 0.988 vs 0.881).
- However: **(1)** only one strictly matched seed exists (Stage 1 control prior was trained only for
  seed 27182), while the fixed gate requires ≥2/3 seeds; **(2)** Arm B failed its own held gate, so
  it is not a clean accepted arm; **(3)** the steps-to-bar indicator points the other way. Per
  `WORKING_RULES.md` §3, this is **suggestive only** — transfer is not established.
- No gate widened: Arm B's `held 0.875 < 0.90` is recorded as a real failure.

## Next
If CPU allows, train Stage 1 control priors for seeds 16180 and 43219 and their matched three-hop
arms before making any 3-seed transfer claim. The novel-label composition lesson
(`NOVEL_LABEL_COMPOSITION_LESSON_PLAN.md`) remains pre-registered and unrun.
