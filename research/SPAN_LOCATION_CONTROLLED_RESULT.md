# Unmarked-span location — CONTROLLED RESULT (2026-11-24)

Pre-registered controls in `SPAN_FULLSEQ_PRELIMINARY.md` and review recommendation. Method: score
each candidate start by mean cosine of the FULL target token sequence against the passage window,
using the frozen accepted base's raw token embeddings. Scratch, `c91a3c2d…` untouched, no promotion.

## Result: ALL fixed gates pass — 3/3 seeds
| Seed | start accuracy | held exact | shuffled null | const-position |
|---|---:|---:|---:|---:|
| 4321 | 1.000 | 1.000 | 0.000 | 0.275 |
| 777 | 1.000 | 1.000 | 0.005 | 0.275 |
| 999 | 1.000 | 1.000 | 0.005 | 0.250 |

Bar: start ≥0.95, held exact ≥0.95, shuffled null <0.20 — ALL PASS. Constant-position base rate ~0.26
(expected given 3–5 words), so the 1.0 is not positional.

## Controls that were included (review-aligned)
1. **Duplicate target-token distractors** — other words can share the target's first token.
2. **Varied surrounding contexts** — each target in random word sets of size 3–5.
3. **Variable target lengths** {3,4,5,6} tokens (byte-only, all trained inputs).
4. **Shuffled-passage null** — same tokens, random order: 0.000–0.005, so matching is content-based,
   not a positional/count artifact.

## Debug history (why earlier attempts failed)
- Content keys from hidden states: ~0.2 (untrained merge embeddings / no alignment).
- Raw single-token embedding dot: ~0.185 (duplicate IDs tie; magnitude bias).
- Cosine single-token: 0.785 (magnitude removed).
- **Full-sequence cosine: 1.0** — using all tokens disambiguates repeated first tokens.

## What this establishes / does not
Establishes: the frozen base's embedding geometry supports locating a requested token sequence in an
unmarked passage, with a proper null. This is content-based selection — the capability the marked-
source copier lacked — demonstrated in a controlled scratch test.
Does NOT establish: integration into the model's inference, natural-language prompts, or general
understanding. It is a mechanism for FINDING a span; composing/answering with it is a separate
design. Milestone ≠ goal. No checkpoint/ledger change; accepted student `c91a3c2d…` protected.

## Next (design before code, not run)
Design an adapter that uses this selector to find a span in a real passage, then hands it to the
validated readout to copy — with fixed gates, retention, and no promotion from research. Keep the
accepted student and current adapter separate until then.
