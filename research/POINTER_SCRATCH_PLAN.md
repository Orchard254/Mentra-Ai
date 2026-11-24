# Pre-registered scratch pointer/copy falsification (2026-11-24)

Status: **pre-registered, NOT RUN.** Owner granted full authorization to pursue the emission fix.
This is the ONLY untested mechanism targeting the bottleneck; run in scratch (fresh model, temp dir,
no repo/ledger/checkpoint changes) before any new-lineage commitment.

## Why this and not another closed-set lesson
Every accepted lesson (category, two-hop, three-hop) passes gates but uses yes/no answers — the
emission ceiling is unchanged. Per owner Rule 1, a working idea can still be wrong. The tied head
cannot emit token IDs never trained as outputs (scratch copy 0.000 all seeds). A pointer readout
reads the answer token from the prompt by position, bypassing the output head — the classic small-
model copy mechanism, never tested here.

## Task
Copy a random token string from prompt to answer. Prompt `[BOS, COPY, s0..s5, SEP]`; answer `s0..s5, EOS`.
Training labels are SOURCE POSITIONS (2..7), not token IDs — so held-out token IDs need no output row.

## Mechanim (scratch wrapper over LanguageConfig.foundation, frozen 4096 BPE)
- Pointer scoring: bilinear attention `score_j = (Wq·h_last) · (Wk·h_j)/sqrt(d)` over source positions 2..7.
- Train: cross-entropy of pointer distribution against the source position of each answer token.
- Infer: at each step, argmax pointer over 2..7, emit the token at that source position; EOS after 6.
- Baseline control: plain tied-head model, same task/strings, argmax over vocab (expected ~0.00).

## Data
TRAIN pool ids 101..360 (260 tokens), HELD pool 1000..1259 (260 tokens, never used in training strings).
String length 6. Seeded per run, disjoint TRAIN/HELD strings.

## FIXED bar (set before running)
- **PASS:** held-out exact ≥0.95 on all 3 seeds → mechanism works; new-lineage copy/pointer justified.
- **FAIL:** <0.95 on all 3 seeds → ceiling confirmed at this scale; do not start a lineage.
- **MIXED:** inconclusive; record, no commitment.
3 seeds {4321,777,999}, baseline 1 seed, ~2000 steps. CPU, temp only. All negatives preserved.
