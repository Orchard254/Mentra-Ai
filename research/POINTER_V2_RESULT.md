# Pointer v2 RESULT — memorization, not generalization (2026-11-24)

Pre-registered design in `POINTER_V2_DESIGN.md` (one-pass read, explicit step coordinate, no
exposure bias). Bar unchanged: train ≥0.95 AND held ≥0.95 on all 3 seeds. Scratch only, temp dir.

## Result: FAIL — 0 of 3 seeds pass
| Seed | train exact | held exact | final loss |
|---|---:|---:|---:|
| 4321 | 1.000 | 0.005 | 0.0000 |
| 777 | 1.000 | 0.000 | 0.0001 |
| 999 | 0.010 | 0.005 | 0.7940 |

Seed 999 curve: held 0.04 (s500) → 0.96 (s1500) → 0.00 (s2000) with train 0.98 → 0.00 — a
memorize-then-collapse trajectory. `ALL PASS = False`. No lineage, no ledger change.

## Diagnosis corrected (Rule 1 applied to my own hypothesis)
My exposure-bias diagnosis was WRONG. v2 removed exposure bias entirely (statically verified:
generation independent of emitted tokens), yet held accuracy stayed ~0.00. The failure is
**memorization of the training strings**, not step-tracking. Evidence:
- train 1.000 with loss ~0 on 2 seeds while held ~0.00 — perfect fit, zero transfer.
- v1 seed 777 hit held 1.0, so the readout CAN emit unseen tokens; v2 shows the training regime
  doesn't teach a general read rule.
- Root cause: 6000 strings drawn from a 260-token pool, 2000 steps. The pointer memorizes the
  source-position sequence for each training string instead of learning "read the i-th source token."
  This is the same lesson the project's accepted lessons already established: varied operands +
  minimal pairs produce generalization; volume + fixed pool produces memorization
  (`TRAINING_METHODOLOGY.md`, `CATEGORY_V3_RESULT.md`).

## What this means (Rule 6, no limitations)
Still no machine limit — v1 seed 777 proves emission of unseen IDs is achievable. The idea/test
design failed: it gave the student a way to memorize instead of a reason to generalize. The next
design must force generalization by construction, not hope for it from more steps.

## Next (design reasoning, NOT run)
A held-out OPERAND test: train on a small set of strings but with every token position varied across
all 260 pool tokens and a **strict disjoint held token set**, plus a constant-answer control; the
pointer is forced to learn a positional read independent of token identity. Pre-register with
train/held split by TOKEN (not by string) and a fixed bar. Keep `c91a3c2d…` protected.
