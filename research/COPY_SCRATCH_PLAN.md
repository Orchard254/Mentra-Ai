# Scratch copy-mechanism test — pre-registered (2026-11-23)

Status: **pre-registered, NOT RUN.** This is the "third path" from review: before Option B
(new-lineage copy/pointer) and before more closed-set lessons, test the copy mechanism on a
FRESH SCRATCH model in the same cheap setup used for the lookahead work. No new lineage, no
checkpoint/ledger/src changes, no commitment.

## Why
Review found the classic small-Transformer copy curriculum was never tested: the byte-emission
tests were generative (answer not in prompt), and pointer decode was inference-time only (0/120).
This is that missing test, isolated and cheap.

## Task
Given a prompt containing a random token string, copy that exact string to the answer.
Format: `BOS COPY <tok...> EOS` → `<tok...> EOS` (answer tokens appear verbatim in prompt).
Token IDs are from the frozen 4096 BPE. Strings are drawn from TRAIN tokens for fitting and
from a disjoint HELD-OUT token set never seen in training (the copy of unseen tokens is the point).

## Setup
- Fresh scratch `LanguageConfig.foundation()` (4L/d256/tied head), seeded per run — same shape
  as the accepted student, no new architecture.
- Optimizer: AdamW, lr 1e-3, weight_decay 0.01; ~2000 steps, batch 32; CPU, 2 threads.
- Data: random strings of fixed length 4–6 tokens. TRAIN token pool vs HELD-OUT token pool
  (disjoint by token ID). Several thousand train strings; a few hundred held strings.

## Arms
- **Baseline:** plain next-token emission of random strings with NO copy cue (canonical prompt,
  answer not present in prompt). This is the already-measured emission regime — expected low.
- **Copy arm:** the prompt carries the exact string; the target is to reproduce it.

## Rigor (fixed before running)
- **3 seeds** (4321, 777, 999) for the copy arm; report each seed's held-out exact-match.
- Report baseline final for reference (1 seed sufficient for the control).
- Scoring: greedy exact-match on held-out strings (full string + EOS), plus teacher-forced
  next-token accuracy as a diagnostic.
- Save per-seed samples of failures.

## FIXED BAR (unchanged once set)
- **PASS copy mechanism:** held-out exact-match ≥ 0.95 on **all 3 seeds** → the mechanism works;
  Option B (new-lineage copy/pointer) becomes justified and can be scoped with evidence.
- **FAIL:** held-out exact-match < 0.95 on **all 3 seeds** → Option A is the real limit at this
  size; the next question is capacity, not mechanism.
- **MIXED:** inconclusive; no decision, record and stop.

## Governance
Read-only research: temp dir only; repo/checkpoint/ledger/src untouched. Accepted student
`98cec6c3…` protected. No gate widened, no new lineage, no expensive in-lineage run. If the bar
passes, do NOT start Option B unilaterally — present the evidence and scope it for owner direction.
