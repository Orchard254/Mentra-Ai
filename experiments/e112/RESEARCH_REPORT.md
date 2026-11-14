# E112 adjudication: new word memory, no transfer to unfamiliar letters

Research completed on 2026-11-14 using PyTorch 2.10.0+cpu and Python 3.13.5. The exact three-seed counts, per-hole counts, hashes, source/target protocols, old model lineage, and individual errors are machine-readable in `summary.json` and `results/seed_*/`.

## Models

The parent lineage from E111 loads six frozen modules (source, recognizer, POS, reverse pointer, command router, fixed-bank sentence cloze), **118,573 total parameters**. E112 does not update a single parameter from that list. The new character head has **27,306 trainable parameters** and the new familiar-memory head **30,466**. They are separate, not a single end-to-end model. The E108 failed pseudolabel adapter is excluded. The original E105 model checkpoints remain unavailable.

## Actual repeated-run findings

| Test | Trial score | Interpretation |
|---|---:|---|
| 114 familiar full-word IDs × 3 reserved corruption severities × 3 seeds | **974/1026 = 94.93%** | Good recall from learned closed 114-word bank; not a novel-word test |
| 14 high-error word identities × 3 hole counts × 3 seeds | **126/126 = 100%** | Those previously difficult *other-task* words now restored under reserved masks |
| Unique compatible word in the exact train 114-word bank | **978/1026 = 95.32%** | Better than neural; no proof of efficiency/improvement |
| Character model on 270 wholly new word identities × 3 hole counts × 3 seeds | **208/2430 = 8.56%** | Weak generalization to genuinely unknown words |
| Same character model with random frozen embedding control | **200/2430 = 8.23%** | Difference too small to establish reuse benefit |
| Character model on 270 random nonce strings × 3 hole counts × 3 seeds | **37/2430 = 1.52%** | Arbitrary missing letters are not inferable without hints |

One / two / three holes in the *familiar* memory head: **342/342**, **324/342**, and **308/342**, respectively. Wildcard dictionary: **342/342**, **324/342**, **312/342**.

The old E106 source recognizer itself, on just its own 110 words after deleting underscores, scored **321/330** for one missing letter, **75/330** for two, and **66/330** for three. The new word-ID head improves multi-letter recall in the full 114-word bank but does not outperform a simple exact-pattern dictionary baseline.

## Data provenance and checks

The 14 weighted historical difficulty words are blanket, kettle, crystal, brother, feather, bridge, capture, combine, calculate, escape, monitor, compare (from E111's E107/E108 POS-errors report), plus exasperation and expensively (from real E109 reversal errors). They appear in the training corpus, not as entirely unseen word types. The 900 novel-word training items, 126 development word types, and 270 heldout word types are selected with a fixed seed and per-length balance from installed offline cmudict; the heldout words are not present in earlier E106/E109/E110/E111 word exposures. Separate 270 random nonce items are also held out. Same novel word identities recur across the three parent seeds, so denominators include repeated judgments.

Masks preserve the total length and visibly replace exactly 1, 2 or 3 letters with underscores. The character model is only evaluated on masked outputs; visible characters are copied. The familiar memory head is a new classifier with all 114 word IDs explicitly labeled during training, using *different withheld masks* on the same words for its exam. No sentence, pronunciation or semantic clue is available.

A strong result here would have required **clear advantage over controls on genuinely new word types** with fixed independent evaluation. That did not occur. Keep E112 as developmental evidence and do not merge, promote, or claim autonomous general-language spelling correction.