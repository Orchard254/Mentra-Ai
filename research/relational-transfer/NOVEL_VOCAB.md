# Novel-vocabulary pool for transfer exams (2026-11-21)

Status: **verified, ready to use**. Built by a read-only agent; all analysis scripts
live in `C:\Users\orcha\AppData\Local\Temp\opencode\` (not committed). Use these nouns
as genuinely novel answer vocabulary for the relational-transfer and rehearsal
validation experiments.

## Why these nouns
All 30 satisfy (verified in code against the frozen 4096 byte-BPE tokenizer):
1. **Disjoint from every TRAIN pool** — checked lowercase/capitalized/upper/+s/+es/
   -y→-ies/-f→-ves against a 298-word exclusion set built from semantic_roles.NOUNS/
   VERBS, role_generalization.NOUNS/EXTRA/DEV/TRAIN, THEMES, surface_form.WORDS,
   greetings NAMES, context_facts.PURPOSES. Also scanned all scripts/*.py and all 38
   output/**/*.jsonl for whole-word hits — none.
2. **Raw-byte first token** (ID 4–259) — the first answer position is the highest-
   leverage argmax decision; a raw-byte embedding is not part of the frequent
   whole-word "answer-initial" attractor (`otter→tree` snap), so these nouns avoid
   the dominant failure mode.
3. **2–5 tokens** — few sequential argmax decisions.
4. **No merge collision** with any taught content-answer token or function word.

367 candidates screened; 366 disjoint; 159 eligible; cleanest 30 reported.

## The pool (ranked: raw-byte first, then token count, then alpha)

| noun | token IDs | decoded | #tok |
|---|---|---|:--:|
| bay | [102, 376] | b, ay | 2 |
| cello | [103, 1713] | c, ello | 2 |
| fog | [106, 1275] | f, og | 2 |
| gear | [107, 685] | g, ear | 2 |
| gem | [107, 468] | g, em | 2 |
| hail | [108, 638] | h, ail | 2 |
| jaw | [110, 695] | j, aw | 2 |
| jet | [110, 331] | j, et | 2 |
| mist | [113, 1338] | m, ist | 2 |
| slate | [119, 1900] | s, late | 2 |
| sword | [119, 924] | s, word | 2 |
| wool | [123, 1413] | w, ool | 2 |
| axle | [101, 124, 311] | a, x, le | 3 |
| barrel | [102, 278, 735] | b, ar, rel | 3 |
| cactus | [103, 1383, 330] | c, act, us | 3 |
| cedar | [103, 350, 278] | c, ed, ar | 3 |
| cinder | [103, 713, 263] | c, ind, er | 3 |
| crab | [103, 118, 352] | c, r, ab | 3 |
| crown | [103, 118, 1747] | c, r, own | 3 |
| doll | [104, 409, 112] | d, ol, l | 3 |
| frost | [106, 402, 306] | f, ro, st | 3 |
| harp | [108, 278, 116] | h, ar, p | 3 |
| hinge | [108, 280, 105] | h, ing, e | 3 |
| kayak | [111, 376, 438] | k, ay, ak | 3 |
| badger | [102, 348, 107, 263] | b, ad, g, er | 4 |
| cicada | [103, 398, 348, 101] | c, ic, ad, a | 4 |
| cliff | [103, 371, 106, 106] | c, li, f, f | 4 |
| gecko | [107, 324, 111, 115] | g, ec, k, o | 4 |
| harbour | [108, 278, 102, 418] | h, ar, b, our | 4 |
| velvet | [122, 317, 122, 331] | v, el, v, et | 4 |

## Rejected examples (why — avoid reintroducing these)
- `ruby` — appears in greetings NAMES_TRAIN (exclusion set hit).
- `bone` — appears elsewhere in repo scripts/data (caught by whole-word scan).
- `scarf` — middle token `car` is a `surface_form.WORDS` answer token (collision).
- `apron`/`candle`/`minnow`/`oasis`/`piston`/`wagon`/`sand`/`wand` — function-word merges.
- `lantern`/`bucket`/`anvil`/`needle`/`pulley`/`sponge` — merged whole-word first token.
- `dew`/`jug`/`lens`/`dune`/`mite`/`helmet`/`tuba` — appear elsewhere in scripts/data.

## Use instructions
When building a novel answer exam, assert disjointness in code at runtime (this
pool is static; a future generator change could invalidate it). Pair with the
byte-decomposition result: if emission via single-byte sequences is needed, these
nouns' canonical merges are listed above for the wrapper to override.
