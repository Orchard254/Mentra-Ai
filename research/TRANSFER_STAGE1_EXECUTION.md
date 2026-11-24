# Transfer Stage 1 execution (2026-11-24)

Pre-registered in `TRANSFER_STAGE1_REFINED.md`. Same three-hop lesson, seed 27182, from two
ancestors that BOTH lack the three-hop skill:
- **Arm A (more-prior):** `5921b1b0…` (category + two-hop) — ALREADY RUN at `output/three-hop-v1/`.
- **Arm B (less-prior):** `5093732c…` (category only) — one new ~43 min run via
  `--parent-checkpoint output/category-relation-v3/seed-16180/step-00002800.pt --allow-transfer-parent
  --no-ledger --out-base output/transfer-stage1`.

Compare sealed accuracy (eval_results.json) and acquisition (loss_history dev loss at steps
0/560/1120/1680/2240/2800, plus saved step checkpoints). Fixed gates from the plan: new skill
≥0.95 with per-class ≥0.95, held/broken ≥0.90, termination 1.0, retention ≥0.95 on Arm A.
**Transfer verdict is SUGGESTIVE ONLY** — arms have unmatched total prior cost. No promotion.
