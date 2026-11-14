# E118 research contract — contextual missing-letter disambiguation

## Owner's request
After E117 demonstrated reversible word correction, test the non-invertible case: multiple known words fit a masked string, and the surrounding sentence must distinguish them.

## Scientific hypothesis
A new context-sensitive head trained on masked English sentences will outperform the previously learned E112 **mask-only** frozen word-identity memory on unseen sentence templates, without changing any earlier model weights. Using E112 memory priors should be separately tested for added value.

## Pre-training dataset and split
- 12 ambiguous exact-mask groups; 21 different known answer words, all in the E112 frozen vocabulary of 114 words. The masked text explicitly identifies length and missing-letter positions.
- Human-authored sentence examples: 150 train, 50 development, 50 new paraphrase templates, 50 new semantic-cue contexts. Same lexical word identities across all splits, but each full sentence unique. Some contexts reuse familiar cue words; the final cue-transfer split introduces different wording and distinctive new clues.
- The answer word is **never supplied as input**, and the masked spelling admits 2–3 legitimate candidates from the predefined bank. Correct output is supplied *only as a supervised training target*.
- Compare pattern-only E112 memory, learned TF-IDF logistic regression, new lexical neural context model, new lexical neural + frozen E112 memory scores, and shuffled-context damage control.

## Freeze and lineage
- Restore exactly the saved E106 surrogate source+recognizer, E108 POS head, E109 reverse, E110 router, E111 cloze, E112 known-word memory, E116 natural-error detector, and E117 candidate head.
- Frozen existing parameters: **153,952 per seed**; no optimization of any parent component.
- New trainable parameters: **87,669** lexical-only or **87,670** with trainable memory-score scaling.
- All source/recognizer/POS/reversal/router/cloze/memory/error-detector/correction weights fingerprinted before and after; old E106/E112 regression snapshots must match byte-for-byte.
- E105 original checkpoint was never available: this remains surrogate research, not a native single-student accepted Academy checkpoint.

## Pass / fail conditions
- Run three source seeds and train new heads; only development results select checkpoints. Report both test splits without post-test tuning.
- Show actual different outputs for identical mask in different contexts.
- Show drop under shuffled context.
- Explicitly disclose any failure to beat simple TF-IDF; an improvement over E112 alone does **not** demonstrate neural advantage or semantic understanding.
- No main merge/Academy promotion. No full-repository CI claim.