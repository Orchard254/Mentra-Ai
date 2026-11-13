# E100 — Freeze previous neural knowledge; teach only unseen word lists; test in sentences

**Status: exploratory; stage NOT graduated, all previous model weights preserved.**

## Hypothesis

Give Mentra lists of nouns and verbs that its existing model has never seen. Freeze **all** E99 neural weights; train only a separate small head from labeled **isolated words**; then examine new words in **sentences that were not used to train the head**.

## Protocol

- Start from five saved E99 \`refresh_last\` model checkpoints (seeds 20261113–20261117).
- Validate all pretrained-model hashes and saved checkpoint file SHA-256 values; original weights remain entirely frozen and original files unchanged.
- Give exactly **80 isolated labeled-word observations**: **32 noun-only words**, **32 verb-only words**, and **eight dual-role words** each shown once as NOUN and once as VERB. No sentence examples appear during training.
- Train two small new neural classifiers for 450 updates each. One uses a frozen **context-free word** representation, the other uses the frozen **sentence-context GRU** on a one-word input.
- Examine each on **640 new sentence examples/seed** using the taught target words and context structures resembling prior grammar experience. Also test 96 sentences per seed using target words **never listed**.
- Controls: the untouched old frozen classifier, shuffled word-label training, and replacing every target word in the test with the same unseen dummy string \`zzzz\`.
- Five independent random seeds, fixed 450 updates; no learning on examination sentences.

## Mean accuracy across five seeds

| Learner | Isolated lists | Taught words in new sentences | Never-listed words in sentences |
|---|---:|---:|---:|
| Original frozen E99 model (no extra teaching) | 49.25% | **96.91%** | **96.67%** |
| New lexical classifier trained on isolated lists | **90.00%** | **90.00%** | 61.67% |
| New contextual classifier trained on isolated lists | **90.00%** | **51.34%** | 47.08% |
| Shuffled-label lexical control | 48.00% | 48.00% | 48.33% |

Lexical head reaches **100% on the 64 single-role word types**. The eight dual-role words occur under both labels, so any purely word-identity classifier necessarily mislabels half of their instances. Its maximum in the full 80-label list and this balanced 640-case test is **90%**. Recognizing the same lexical word regardless of sentence is NOT evidence of learning contextual grammatical roles.

### Old pretrained model per seed: 640 sentence-role decisions each

| Seed | Frozen old model | Word-only lexical head | Isolated-to-context head | Old model with target replaced by \`zzzz\` |
|---|---:|---:|---:|---:|
| 20261113 | 93.91% | 90% | 54.38% | 93.75% |
| 20261114 | 99.69% | 90% | 57.34% | 100% |
| 20261115 | 99.84% | 90% | 57.03% | 100% |
| 20261116 | 97.03% | 90% | 81.88% | 100% |
| 20261117 | 94.06% | 90% | 6.09% | 93.75% |

**Crucial masking control:** replacing **every** new word with the identical meaningless \`zzzz\` in otherwise unchanged sentences produced **97.50% mean accuracy**. This shows the frozen old model is **predominantly recognizing sentence arrangement/context**, not lexical identity or word meaning.

**Gate FAIL:** only 3/5 old-model seeds reached 95% in the listed-word sentence exam; isolated-to-context head sometimes catastrophically fails.

## Representative errors

- \`my lantern might change today\` — NOUN expected; previous model VERB
- \`my pencil might change today\` — NOUN expected; previous model VERB
- \`my valley might change today\` — NOUN expected; previous model VERB
- \`we could mix later\` — VERB expected; previous model NOUN

The word-only learner also cannot distinguish whether \`sail\`, \`march\`, \`spark\`, \`hammer\`, \`wave\`, \`hike\`, \`hug\`, or \`stamp\` are functioning as nouns or verbs, because each appears with both labels but no sentence context.

## Interpretation / safeguards

- **Supported:** earlier frozen grammar representations are useful for familiar sentence structures containing brand-new words; old weights stayed byte-for-byte unchanged.
- **Not supported:** isolated word-list training produces contextual understanding or automatically improves over the frozen model.
- **Not supported:** this model understands the meanings of unfamiliar nouns, or has demonstrated grammar transfer to unseen sentence structures. The placeholder control makes this limitation particularly important.
- **No official Mentra F1/F2 checkpoints or production learning state altered.**
- Eight focused offline tests passed. GitHub Actions and full repo suite not verified.

**The complete executable script, full 5-seed predictions (20 CSVs), 5 original checkpoint copies, 10 new heads, and 8 tests are in the conversation's E100 ZIP artifact. This PR deliberately contains the report rather than claiming the binary models or runnable source have been committed to GitHub.**

**DO NOT MERGE.** Follow-up scientific question: can a small new fusion module combine frozen syntactic context with separately learned lexical knowledge, including ambiguity, using carefully controlled sentence labels and no changes to old weights?
