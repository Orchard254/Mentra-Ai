# Mentra Reasoning Primitives v0.1.0

Six tiny reasoning skills, written as plain-text questions and answers. It is a separate dataset from the English curriculum pilot and is meant to be mixed in as an early stage or alongside it.

| Stage | Example | Expected answer |
|---|---|---|
| same_different | `7 compared with 7` | `SAME` |
| matching | `A = red, B = blue. What matches B?` | `blue` |
| position | `What is first in 8, 3, 6?` | `8` |
| ordering | `Arrange 3, 1, 2 from smallest to largest.` | `1, 2, 3` |
| quantity | `How many items: ● ● ●?` | `3` |
| relationships | `A is larger than B. B is larger than C. Which is largest?` | `A` |

## Files
- `train/reasoning_drills.jsonl`: 24,000 records (4,000 per stage), levels 1-3.
- `dev/reasoning_drills.jsonl`: 2,400 records, same difficulty mix, prompts disjoint from train.
- `test_length/reasoning_drills.jsonl`: 2,400 records, level 4 only (longer lists, bigger numbers, more entities). Measures whether the model generalises beyond the lengths it trained on.
- `generator/generate.py`: regenerate or scale up (`--train 20000`, new `--seed`).
- `generator/verify.py`: re-solves every record from its prompt text and checks hashes and disjointness. Run it after any change.
- `manifest.json`, `metadata/sha256_manifest.json`, `metadata/samples.md`.

## Using it
- Train on the `text` field: `Question: ...\nAnswer: ...`. Compute loss on the answer tokens only if your trainer supports masking; otherwise train on the whole text.
- Fit the tokenizer on train only. Keep digits, `●■▲★◆♥` and the words in the vocabulary (check they are not split into many byte pieces).
- Add BOS/EOS per record and do not pack across records.
- Mix with language data rather than training on this alone, so it does not crowd out the English stages.
- Answers are computed, never hand-written, and the verifier re-derives them independently (0 failures at packaging time).

## Limits
- Templated and synthetic: it teaches the skills, not language variety. Expect near-perfect scores quickly; the real test is `test_length`.
- `quantity` train is mostly level 3: the level 1-2 prompt space is small and was used up by de-duplication.
- `dev` is not sealed. Generate a private test set with another seed and keep it outside the training repo before reporting results.
- Owner review is needed for licence and publication terms.
