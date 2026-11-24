# Pre-registered validation — position-addressed readout in the real V2 setting (2026-11-24)

Status: **pre-registered, NOT RUN.** Motivation: pointer v4 passed 3/3 seeds in scratch with abstract
IDs, but a milestone is not the goal. This validates the mechanism under the FROZEN 4096 byte-BPE
tokenizer and real text strings before any integration/new-lineage decision. Accepted student
`c91a3c2d…` untouched; scratch, no ledger/lineage change.

## What "real setting" means here (from reading bpe.py / checkpoints)
- Byte tokens are IDs 4–259; merges are ≥260. Real nonce words encode to MULTIPLE token IDs, some
  merged: `narwhal -> [114,278,385,293]`, `blik -> [102,1272]`.
- Scratch v4 copied length-6 arbitrary ID strings. This test copies the token-ID sequence of a real
  nonce WORD from a prompt to the answer, using the frozen tokenizer.
- Answer is a closed-set `yes/no` (the accepted student's emission domain) OR the copied token string
  via the readout — this test targets the readout's ability to emit the unseen string.

## Design (smallest change: keep v4 readout, change the data to real tokens)
- **TRAIN words:** random letter strings whose encoding contains NO held ID.
- **HELD words:** strings constructed around a held merge token (ids 1200..1229, e.g. `mon`, `mus`,
  `meaning`), so their encoding contains a token ID never used as an input in training. Disjoint by
  token ID and by full string. Design correction: an earlier "rare high-merge id ≥3000" split gave
  only 27 length-6 held words; the id-set exclusion gives 613 per 5000 draws. Fixed length 6 tokens.
- Prompt: `BOS COPY <word tokens> SEP`; answer: `<word tokens> EOS` (readout reads source positions).
- Readout: learned position keys (no content path) + step coordinate — EXACTLY v4's mechanism, no
  architecture change beyond the added readout. No dependence on emitted tokens.
- Baselines: (a) plain tied-head model on the same task (expected ~0 on held); (b) constant-position
  readout control (<0.20).

## FIXED gates (pre-registered, before running)
- Held-word exact (full token-ID sequence + EOS) ≥0.95 on ALL 3 seeds.
- Train-word exact ≥0.95 (diagnostic). Constant-position control <0.20.
- Termination 1.0. No forgetting test here (scratch has no prior skills).
- ALL pass → readout works on real tokenized words; THEN scope integration with a separate plan.
- Otherwise → record negative, keep `c91a3c2d…`, debug the reason. No post-hoc tweaks.

## Cost
~3 × 5 min = ~15 min CPU scratch, read-only. Negatives preserved.
