# E109 — Reverse spelling recovery (research-only)

**Owner request (2026-11-14):** Show examples of reversed words with their correct spellings, train Mentra to correct previously unseen reversed words, and **freeze earlier capabilities**.

## Parent and constraints

- Use exact existing local **E106 surrogate** saved source and word-recognition model, plus the **E108 Stage-A noun/verb head** (`split_17`) for each of seeds 1301–1303.
- Do not load E108's failed adapter; do not update any earlier parameters; make a separate new reversible spelling task head.
- Do not use the unavailable E105 real checkpoint or claim Academy progression. Do not modify official `main` or merge.
- Only word-level pairs are supervised: reversed spelling and correct word. No teacher pointer/position labels, noun/verb labels or explicit reverse-operation label to the head.
- Train a length-aware, differentiable source-copy pointer and learn its alignment with neural optimization. The copying inductive bias must be disclosed.
- Predeclare distinct train/development/held-out real-word/held-out nonce-word sets; no optimizing on final targets; lengths 4–12 only.
- Report classical deterministic reversal baseline (should score 100%), an untrained head, and a matched head trained with random frozen character embeddings. Count all parameters and steps.

## Expected evidence

- Actual old source/head/POS SHA-256 parameter hashes unchanged and old predictions exactly identical, including previously learned English words and E108 novel labeled items.
- Three independently seeded training runs; real optimizer weight changes; exact checkpoint serialization/reload and failure on tampered parent.
- Any misses preserved, source `cmudict` version pinned, training/device/time reported.
- **Promotion gate:** no promotion or merge: protected independent exams, lineage continuity to the real accepted Academy student, and accepted F1–F4/K0 are still missing. This research does not certify general lifelong learning.