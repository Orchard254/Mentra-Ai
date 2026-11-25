# Colab matched-cost transfer Stage 1 — completed (2026-11-25)

Status: **research arm, no promotion.** Ran in the Colab notebook cell 4 with the explicit
`--portable-parent-file-sha` flag (`f0c71797`, `dab5eb01`, `348734c2`). Fixed gates unchanged.

## Observed (live notebook output)
- `PORTABILITY weights digest 5093732c0d078326 -> 4312469dc6d0a040`
- `CONTROL PRIOR parent: V2/comprehension/category-relation | 4312469dc6d0a040`
- `CONTROL PRIOR done seed 27182: step 2800 weights f9b23ef7987f32ea…`
- `lesson exit code 0`; results copied to `MyDrive/Mentra/results/transfer-control`.
- Parent file SHA verified before training: `6777c94f…` (byte-identical to the accepted
  `5093732c…` category checkpoint).

## What it establishes
The Colab setup is now genuinely usable for a bounded research lesson: direct GitHub clone, data
bundle staging, file-SHA-verified parent, lesson completion, and Drive result persistence. The
portability flag works as designed — canonical `load()` was never weakened.

## Critical caveat — do NOT mix environments in the transfer comparison
The Colab control checkpoint's weights SHA is `f9b23ef7…`, while the **local** control checkpoint
from the identical script/seed is `6247f6f6…`. The serializer-dependent digest normalization and
the environment's Python build make the two runs numerically distinct. Arm A (three-hop from
`5921b1b0…`) was trained locally, so the controlled transfer comparison must use the **local**
Stage 1 checkpoint. Colab's run is an independent demonstration, not a second sample for the gate.

## Decision
- Use local control checkpoint `output/transfer-control/seed-27182/step-00002800.pt`
  (weights `6247f6f6b36e800e286d1d6fa9403c37c57394f656a71b6852a6fc74dcd0e5f2`,
  file SHA `f65c5dee3c9a66b0ebd5db2f035dae93fae8924c3e28a74de2b7207a9acdfea7`) for Stage 2.
- No promotion from either environment; `c91a3c2d…` frozen.
