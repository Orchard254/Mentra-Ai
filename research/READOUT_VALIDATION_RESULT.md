# Readout validation in real V2 tokenizer — RESULT (2026-11-24)

Pre-registered in `READOUT_VALIDATION_PLAN.md`. Position-addressed readout (v4 mechanism) tested on
REAL frozen 4096 byte-BPE nonce words. Held split = merge token IDs 1200..1229, never used as inputs
in training words. Fixed length 6 tokens. Bar: train+held ≥0.95 all 3 seeds, control <0.20.
Scratch only, temp dir, accepted student `c91a3c2d…` untouched, no lineage/ledger change.

## Result: ALL PASS — 3/3 seeds
| Seed | train | held | control | wall |
|---|---:|---:|---:|---:|
| 4321 | 1.000 | 1.000 | 0.00 | 304.3s |
| 777 | 1.000 | 1.000 | 0.00 | 317.9s |
| 999 | 1.000 | 1.000 | 0.00 | 231.9s |

Held exact = 1.0 from step 500. Held samples are exact token-ID copies, including words containing
held merge IDs, e.g. `wxpmonwut → [123,124,116,1200,123,2502]` (ID 1200 is a held token never seen
as an input in training); `kzi. Shcln → [111,126,109,1226,393,114]`.

## What this establishes
- The position-addressed readout generalizes to REAL token strings with unseen token IDs — not just
  abstract scratch IDs. It removes the last "maybe it only works on toy IDs" objection.
- Combined with `POINTER_V4_RESULT.md`: robust across 3 seeds in both abstract and real tokenizer
  settings, with a passing control. Emission of unseen answer-token sequences is achievable.
- This is still a SCRATCH test of the readout alone. It is NOT integrated into the accepted student,
  NOT tested with retention of prior skills, and NOT a new lineage. Milestone ≠ goal.

## Governance / next
- `READOUT_INTEGRATION_PLAN.md` already pre-registers the in-lineage adapter design (fixed gates,
  retention, parent `c91a3c2d…`, ~2 h CPU) with a fixed decision rule and rollback.
- Architecture change needs owner go-ahead per `AGENTS.md:48-49`; owner has granted full
  authorization to pursue the goal, but I will not start the ~2 h run from a research result alone —
  I present this as the decision point.
- Accepted student `c91a3c2d…` SHA verified; no gate widened, no cherry-picking.
