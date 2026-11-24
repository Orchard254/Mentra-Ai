# Pointer v4 RESULT — robust mechanism found (2026-11-24)

Design `POINTER_V4_DESIGN.md`: KEY = learned POSITION embedding (no token-content path, statically
verified), QUERY = learned step coordinate, one-pass read. Bar: train+held ≥0.95 all 3 seeds,
constant-position control <0.20. Scratch only, temp dir, no repo/ledger/checkpoint change.

## Result: ALL PASS — 3/3 seeds
| Seed | train | held | control | wall |
|---|---:|---:|---:|---:|
| 4321 | 1.000 | 1.000 | 0.00 | 222.6s |
| 777 | 1.000 | 1.000 | 0.00 | 218.3s |
| 999 | 1.000 | 1.000 | 0.00 | 260.0s |

Held exact = 1.0 from step 500 onward on all seeds. Held-token samples are exact matches, e.g.
gold `[300,355,359,328,296,315]` → got identical. First run invalidated (bmm shape bug,
`POINTER_V4_HARNESS_NOTE.md`); numbers are from the corrected run.

## What this proves (and what it does not)
- A position-addressed readout emits token IDs NEVER seen as inputs in training, at 100% on all
  seeds. The earlier "emission ceiling" was an idea failure, not a machine limit (Rule 6 confirmed).
- The debug chain had a reason at each step: v1 mixed → emission possible; v2 content keys memorized
  fixed strings; v3 content keys shifted on untrained embeddings; v4 removed the content path and
  generalization appeared. This is debugging, not blaming.
- This is a SCRATCH test with a minimal copy task (length-6 strings, token pools). It does NOT yet
  prove the mechanism works inside the full curriculum student, on natural text, or with retention
  of the 4 accepted skills. It is evidence that a new-lineage design is justified, not a promotion.

## Scope and governance
- Accepted student `c91a3c2d…` untouched. No new lineage started here.
- Material architecture change (adding a readout pathway) requires explicit owner direction per
  `AGENTS.md:48-49` — owner has said full authorization to pursue the goal; still scope carefully.
- Next justified step: pre-register a full new-lineage experiment (fresh foundation init + copy
  readout + full curriculum re-run with all gates) OR a smaller in-lineage adapter test if a
  readout can be added without breaking checkpoint lineage. Present the design + cost for decision.
