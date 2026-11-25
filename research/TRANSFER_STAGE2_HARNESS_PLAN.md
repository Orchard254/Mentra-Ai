# Matched-cost transfer Stage 2 — harness extension (2026-11-25, pre-registered, NOT RUN)

Status: **pre-registered.** Stage 1 (control prior from `5093732c…`) is running in both local and
Colab environments. This plan covers the second stage only.

## Why an extension is needed
`three_hop_lesson.py` currently:
1. calls `accepted(LEDGER)` unconditionally (line 136), even with `--no-ledger`; and
2. its `--allow-transfer-parent` whitelist (`CANONICAL`) contains only already-known checkpoints
   (`c91a3c2d…`, `5921b1b0…`, `5093732c…`) — not the NEW control checkpoint produced by Stage 1.

Arm B of the pre-registered matched-cost test (`TRANSFER_MATCHED_DESIGN_V3.md`) requires training the
**same three-hop lesson from the control checkpoint**. Its weights SHA cannot be known before
Stage 1 finishes, so it cannot be in a static whitelist.

## Smallest change (harness only — gates and learning algorithm untouched)
Add `--transfer-control-weights <sha>` to `three_hop_lesson.py`:
- valid only together with `--allow-transfer-parent --no-ledger`;
- when `--no-ledger` is set, skip `accepted(LEDGER)` entirely (no ledger parent needed for a
  research arm);
- verify `est['weights_sha256'] == args.transfer_control_weights`; otherwise `SystemExit`.

The expected SHA is **recorded from Stage 1's actual output** (not chosen after seeing Stage 2
results), preserving the pinned-parent invariant. No ledger write; no promotion.

## Harness smoke (PASSED — 2026-11-25, before the long run)
Command used the verified local control checkpoint `6247f6f6…` with the pinned SHA and `--smoke`:
`TRANSFER Parent (non-ledger): V2/transfer-control/irrelevant-prior | 6247f6f6b36e800e`
`Status: PASSED | failed=[] | sealed=0.9792 yes=1.0 no=0.9583 | held=0.9938 broken=0.9833 | abstain=1.0 twohop=0.9563`
This validates the harness and the pin; a 100-step smoke is **not** the fixed-gate result.

## Seed-matching caveat (recorded before scoring)
Only Stage 1 seed 27182 exists, so Stage 2 seed 27182 from that control checkpoint is the strictly
matched arm. Arm A's three-hop results cover 3 seeds. Any additional Stage 2 seeds would share the
same Stage 1 ancestor (not per-seed matched control) and must be reported as such, not silently
pooled into a 3-seed transfer claim. ≥2/3 seeds remains the fixed gate; with fewer matched seeds the
verdict is bounded and must be labeled suggestive, not established.

## FIXED gates (unchanged, from TRANSFER_MATCHED_DESIGN_V3.md)
Same sealed/held/broken/retention/termination/letter gates as Arm A; compare steps-to-95%-of-final
and held accuracy on ≥2/3 seeds. If Arm B fails a format/retention gate, the arm is invalid and no
transfer claim is made. Accepted `c91a3c2d…` stays frozen.
