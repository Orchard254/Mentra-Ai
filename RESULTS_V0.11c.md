# Mentra V0.11c — Matched-lexeme format-only diagnosis

**Status:** POST-HOC DIAGNOSTIC; no training, checkpoint selection or promotion. The official model remains V0.3. This report follows the one-time frozen V0.11b audit; all V0.11b formats have now been exposed and are **ineligible for new checkpoint selection**.

## Decision question

Is the severe V0.11b “Who last?” failure caused mainly by using unfamiliar actor/action words, or does changing only the sentence surface form already break a saved V0.10 student?

## Controlled probe

- Load unchanged V0.10 ordinary and contrastive research checkpoints for seeds **1012 and 1013**.
- For each seed, reconstruct the same **48 order-sensitive two-event instances** from the seed's previously held-out V0.10 test pairs (24 lexical pairs, each in both event orders).
- For every instance, retain *identical actors, actions, intended event order, question* (`Who last?`) and correct answer, then render it in each of **12 existing formats**: two V0.10 validation, two V0.10 final, four V0.11b validation, four V0.11b final.
- Score greedy, exact-match last-actor responses, 48 answers for each checkpoint × format. All rendered prompts and four-character answers fit in the 64-byte context; no truncation occurs.
- This reuses already-exposed formats and lexical splits, **not independent test data**. It is suitable only for diagnosing response sensitivity, not claiming generalization or tuning a model.

## Key results: last actor exact-match

| Saved checkpoint | V0.10 final formats (2 × 48) | V0.11b final formats (4 × 48) |
|---|---:|---:|
| 1012 ordinary | **63/96** | **6/192** |
| 1012 contrastive | **68/96** | **3/192** |
| 1013 ordinary | **39/96** | **1/192** |
| 1013 contrastive | **52/96** | **1/192** |
| **Combined (correlated)** | **222/384 (57.8%)** | **11/768 (1.4%)** |

The final V0.11b format results for each checkpoint, in **labeled / connective / compact / temporal** order, were:

- 1012 ordinary: **5, 0, 1, 0** correct out of 48 each.
- 1012 contrastive: **2, 0, 1, 0**.
- 1013 ordinary: **0, 1, 0, 0**.
- 1013 contrastive: **0, 0, 1, 0**.

V0.11b **validation** formats were much easier for the same words and models: total last-actor correct across all four checkpoints was **342/768 (44.5%)**, heavily dependent on family and wording. Thus “newer format” is not inherently impossible; performance changes sharply with the precise surface template.

## Interpretation

**OBSERVED:** A large last-actor accuracy collapse occurs even when the lexical content, correct labels, model weights, and question are held fixed. This rules out **novel vocabulary alone** as a sufficient explanation for the V0.11b failure. The format-only contrast is not a randomized causal test of the learning mechanism and should not be interpreted as evidence of complete rule acquisition.

**PROBABLE FAILURE MODE (hypothesis):** the student relies on template- and punctuation-specific cues, rather than a robust role/order abstraction. We have not identified its internal representations.

**CHECK:** The largest V0.11b test format produces a 51-byte prompt with four-character words, plus a five-byte answer/newline allowance; it fits the 64-token training context. Prompt truncation does not explain the failure.

**LIMITATIONS:** Synthetic nine-letter vocabulary, two source seeds, correlated reversed pairs, short 64-byte contexts, one diagnostic question, no formal uncertainty estimates, post-hoc use of already-observed templates. Do not pool rows as independent Bernoulli trials or use these exposed examples for V0.12 optimization.

## V0.12 decision

1. **No GPU, no bigger model, no additional training on V0.11b test formats.**
2. Freeze *new* training, validation and one-shot final structural families with **disjoint unseen lexemes**, exact lexical/template collision checks and a deterministic rule oracle.
3. Compare equal-update controls against a curriculum that explicitly balances first/last, actor/action and reversed event-order examples across many short structural families. Keep both arms' example pools identical when isolating batch grouping.
4. Rank checkpoints on untouched **validation worst-family four-of-four accuracy**, then overall complete-sentence accuracy and weakest role. Enforce old QA, copy, grammar, order and language retention. Never use final-test scores for hyperparameter or checkpoint choices.
5. Start with an inexpensive smoke run and a small bounded pilot; proceed to replicated two-seed CPU training only after generator integrity and retention checks pass.

The next objective is **robust role transfer across truly novel forms**, not superficial accuracy improvements on familiar wording. This V0.11c document stores the diagnosis without adding weights or another full Library archive.

## Reproduction outline

With the preserved V0.10 research archive restored, generate data using `mentra.contrastive_curriculum.make_dataset(seed)`, take every second `test.groups` group to avoid duplicate V0.10 formats, and for each group's first and reversed four-question blocks retrieve `first_who`, `last_who`, `first_action`, and `last_action` answers. Render those four values into each template in `BENCHMARK_V0.11b_PROTOCOL.json` and the two V0.10 validation/final templates. Append `\nWho last? ` to the rendered sentence, generate nine bytes greedily using `batched_answers`, and check exact match to the group's `last_who` answer. This is only a post-hoc diagnostic and should not be run as a future selection benchmark.
