# E111 — Frozen-parent, error-targeted missing-word exercise

## What the owner asked and what was actually trained

Teach Mentra to complete a missing word; emphasize words the previous learner frequently got wrong. Evidence comes from six E107 and six E108 Stage-A original POS classification trials, excluding the known-failed E108 self-training adapter. Extract `error_selection.json` directly from their saved per-word mistakes. Selected six nouns: **blanket (9), kettle (7), crystal (6), brother (6), feather (6), bridge (6)**. Selected six verbs: **capture (8), combine (7), calculate (6), escape (6), monitor (6), compare (6)**. These counts are *not* independent lexical instances and are not a ranking of semantic performance; they are repeated category mistakes on original fixed word types.

The earlier E110 router is not a cloze or sentence semantic model. This new experimental layer sees a short sentence containing `[MASK]` and outputs the identity of exactly **one of twelve known answer words**. The answer string is a teacher-supplied supervised label, not inferred from prior general language understanding. Every target word is used during teaching.

## Protocol

- 96 manually authored teacher-solved training sentences: 8 per target word; 24 development templates (2/word); 48 heldout sentence templates (4/word). All complete prompts differ; contexts intentionally share some lexical cues. External lexicons are **not** used for these sentences.
- Three distinct previous checkpoint seeds 1301–1303, including actual E106/E108/E109/E110 weights; **E105 original checkpoint missing**. 76,705 previous weights remain unchanged. Pre/post checks include recognition labels, frozen POS, E109 reversal outputs, and E110 COPY/REVERSE outputs.
- Arm 1: E106 word-vector representations frozen; new 41,868-parameter bidirectional recurrent cloze head trained for 650 steps (seed 1301) or 950 steps (seeds 1302–1303). Select checkpoint on **development** exact-response counts.
- Arm 2: TF-IDF train-vocabulary only, a new 8,688-parameter learned lexical head, 950 steps/seed.
- Arm 3: same train TF-IDF + frozen E106 mean context vectors, a new 9,456-parameter learned fusion head, 950 steps/seed. Neither arm modifies the source. Their training targets are word IDs and exam checks output exact words.
- Direct off-the-shelf text-feature comparator: train-only word-unigram/bigram TF-IDF + multinomial logistic regression. Constant-label control receives 4/48 on balanced 12-way test. No context content from validation/test used to fit TF-IDF vocabulary.
- Tests: persisted `weights_only=True` checkpoint reload, fixed candidate vocabulary, parent hash fingerprints, loss updates only in head, heldout sentence and baseline checks. Local CPU/no paid service; no GitHub Actions CI assumption.

## Recorded aggregate outcomes

| Arm | 3-seed train | 3-seed dev | 3-seed heldout sentence-template accuracy |
| --- | ---: | ---: | ---: |
| Word-vector GRU head | **288/288** | **19/72 (26.4%)** | **23/144 (16.0%)** |
| New lexical neural head | **288/288** | **24/72 (33.3%)** | **74/144 (51.4%)** |
| Lexical + frozen E106 neural head | **288/288** | **23/72 (31.9%)** | **71/144 (49.3%)** |
| TF-IDF + logistic baseline | n/a | n/a | **29/48 (60.4%)** on 48 unique templates |
| Constant 12-way guess | n/a | n/a | **4/48 (8.3%)** on balanced 48 templates |

**Important denominator note:** The *same 48 heldout prompts* are run on three independently initialized parent/head lineages. 144 counts are three scores per fixed template, not 144 independent English sentences.

Individual test predictions and failure records are saved in each `results/seed_NNNN/report.json` and `context_controls.json`, as well as corresponding learned checkpoints. Example E111 fusion results on seed 1301: `The software can [MASK] a screenshot.` → `capture` (right); `A woolen [MASK] lay at the foot of the cot.` → `bridge` (wrong; expected `blanket`). All trained-cloze layers have their mistakes included and were not cherry-picked.

## Scientific limits and next design decision

**NEGATIVE for generalization.** Fitting the training sentences perfectly was easy; withheld sentence frames required lexical/contextual cues that E106's previously learned word-identity embeddings did not encode as meanings. The simple lexical TF-IDF baseline beats every neural head. Exposure to hard words as supervised cloze answers alone does not establish contextual semantics or unseen-word comprehension.

Tests were inspected during local development and after the first arm; later control development can contaminate conclusions, so the 48 prompts **are not a sealed independent exam**. No human independent reviewer verified alternative valid answers. Multiple semantically plausible answers may exist outside the fixed bank. No broad language model and no officially accepted foundation stage is claimed.

**Recommended next work:** Do not merely drill the same 12 words for another high training score. Explicitly teach word meanings with varied object/action relationships and grounded, verifiable sentence pair contrasts; preregister new unseen contexts and vocabulary, matched baselines and retention. Preserve E111 as a failed research run. DO NOT MERGE into `main` or promote this as Academy skill.