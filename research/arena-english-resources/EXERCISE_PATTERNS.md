# KICD English exercise-format SPEC (Grades 1–3, 5, 7, 8, 9)

**Date:** 2026-11-19 · **Status:** read-only analysis / pattern specification only
**Companion to:** `REPORT.md` (source & licence boundary)

## Scope and provenance

- Source: KICD curriculum designs already downloaded to
  `C:\Users\orcha\AppData\Local\Temp\opencode\mentra-research\kicd\`.
  No re-fetch was needed; nothing outside the KICD designs was used for this spec.
- Files actually read:
  - `G1to3_English_activities.txt` — KICD *English Language Activities Curriculum
    Design* (Early Years, Grades 1–3). This is the primary source for the lower
    grades: it contains the "Suggested Learning Experiences" that name the
    exercise formats explicitly.
  - `G1to3_LU_align.txt` — Learning Upgrade ↔ KICD alignment; used only to
    cross-check the per-grade topic inventory (e.g. "a/an/the", demonstratives,
    tenses, prepositions, interjections by grade).
  - `G5_English.txt` — KICD *Upper Primary Level Curriculum Designs, Grade 5*.
  - `G7_English_rat.txt`, `G8_English_rat.txt`, `G9_English_rat.txt` — KICD
    *Junior School Curriculum Design, English*, Grades 7/8/9.
  - `Secondary_English_syllabus.txt` — legacy Forms 1–4 topic outline (reference
    only; not an active curriculum track).
- The raw Grades 1/2/3 PDFs are image scans; their `.txt` files contain only page
  markers. All lower-grade findings below come from `G1to3_English_activities.txt`.
- **Nothing was copied into a dataset, training file, source file or config.**
  This document intentionally contains *no verbatim textbook items*. All example
  strings below are invented placeholder shapes written for this spec. KICD
  designs state "All rights reserved"; under the boundary in `REPORT.md` they may
  be used as a *skill outline* (facts/ideas) only.

## How to read this spec

For each pattern:

| Field | Meaning |
|---|---|
| **Grade** | KICD grade/strand where the format appears. |
| **Task shape** | The abstract interaction type, independent of any content. |
| **Prompt template** | A local generator template with `{...}` slots. Bracketed token sets are drawn from the closed inventory — they are *our* generated tokens, not copied text. |
| **Answer label set** | The exact, closed set of machine-facing target strings. One member per item. |
| **Why deterministic** | The rule that makes the label a function of the prompt, with no world knowledge, style judgement or ambiguity. |
| **KICD anchor** | Strand / sub-strand and the activity wording that establishes the format (paraphrased). |

### Determinism criteria (applies to every pattern below)

1. **Closed label set** — the answer is always one of a small enumerated set.
2. **Rule-governed mapping** — a local rule (agreement, proximity, clause count,
   punctuation function, inflection class) fixes the label given the prompt's
   surface features.
3. **Self-contained item** — the prompt carries every feature needed; no external
   passage, picture, prior lesson or cultural fact is required.
4. **Exact-match scoring** — correctness is a string/tag equality check, so raw
   neural responses and accuracy are directly measurable.
5. **Generative reuse** — new items are unseen *combinations* of a known token
   pool, which matches the project constraint recorded in `REPORT.md` ("unseen
   examples = unseen combinations from a known word pool, not unseen vocabulary").

### Important lower-grade framing constraint

KICD is explicit (G1–3 activities, opening note): at Grades 1–3 there should be
**no explicit mention of grammatical terms such as word classes**; learners are
exposed to short, grade-appropriate sentence structures during instruction and
assessment. Therefore, for G1–3 patterns the *machine-facing* label set may use
the grammatical name, but the **learner-facing prompt must avoid grammatical
jargon** — use exposure/gap-fill/completion wording ("Choose the word that fits",
"Finish the sentence"), never "Identify the determiner". From Grade 5 upward the
KICD designs name word classes directly, so prompts may use the terminology.

---

## Pattern inventory

### P01 — Articles: `a` / `an` / `the` choice and error correction

- **Grade:** 7 (Determiners); anticipated in Grade 1–3 exposure and legacy
  Forms 1–4.
- **Task shape:** (a) choose the article for a blank; (b) underline all articles
  in a sentence; (c) match articles with nouns; (d) correct an article error.
- **Prompt template:**
  - `Choose: {article} ___ {noun}.` → `{a, an, the}`
  - `Which word is wrong? {sentence_with_one_article_error}` → `{a, an, the}`
  - `Underline the article in: {sentence}` → span over `{a, an, the}`
- **Answer label set:** `{ "a", "an", "the" }`
- **Deterministic because:** `a`/`an` is decided solely by the first phoneme of
  the following noun (consonant vs vowel sound) and `the` by definiteness, both
  encoded in the prompt; KICD G7 explicitly lists `a, an, the` as the inventory
  and asks learners to "correct errors in sentences that contain articles" and
  "practise matching articles with nouns".
- **KICD anchor:** G7 `10.3.1 Determiners` — "identify articles and possessives",
  "underline articles `a, an, the`", "correct errors … contain articles",
  "matching articles with nouns".
- **Generation note:** keep the noun pool fixed and phonologically unambiguous
  (avoid words like *hour*, *university* unless intentionally teaching the
  exception as its own item family).

### P02 — Possessive determiners

- **Grade:** 7 (Determiners), with G1–3 exposure (possessives "show ownership").
- **Task shape:** gap-fill / pronoun→possessive conversion.
- **Prompt template:** `Finish: {pronoun} → ___ {noun}.`
- **Answer label set:** `{ "my", "our", "your", "his", "her", "their" }` (KICD
  G7 exact inventory; `its` optionally added as an explicitly declared
  extension).
- **Deterministic because:** the possessive form is a one-to-one function of the
  person+number pronoun given in the prompt; fixed six-member set.
- **KICD anchor:** G7 `10.3.1` — "underline articles a, an, the and possessives
  my, our, your, his, her, their"; "construct sentences using possessives".

### P03 — Demonstrative determiners

- **Grade:** 5 (`1.3.1.1`), with G1 exposure (demonstratives this/that/these/those).
- **Task shape:** substitution-table sentence building and gap-fill.
- **Prompt template:** `Choose: ___ {noun_phrase} is/are {near|far} → {demonstrative}`
- **Answer label set:** `{ "this", "that", "these", "those" }`
- **Deterministic because:** a 2×2 feature grid (near/far × singular/plural)
  maps one-to-one onto four forms; both features are stated in the prompt.
- **KICD anchor:** G5 `1.3.1.1 Demonstrative Determiners this, that, these,
  those` — "Make sentences … from a substitution table"; "Use demonstrative
  determiners to fill gaps in sentences". G1 `8.3` lists the same four forms.

### P04 — `to be` present-tense form choice

- **Grade:** 1 (`1.3.1`), with G2/G3 subject–verb agreement continuation.
- **Task shape:** substitution/gap-fill in greetings and self-introductions.
- **Prompt template:** `Finish: {subject} ___ {complement}.`
- **Answer label set:** `{ "am", "is", "are" }`
- **Deterministic because:** standard person/number agreement on an explicit
  subject; three-member set.
- **KICD anchor:** G1 `1.3.1 Verb 'to be' – Present Tense` — identify and use
  `am, is, are`; G3 `1.3` subject–verb agreement (to be).
- **Framing:** no label shown to the learner at Grade 1.

### P05 — `to do` present-tense form + subjective pronoun

- **Grade:** 1 (`2.3.1`/`2.3.2`); G2 continuation.
- **Task shape:** substitution table; pick verb form and pronoun column.
- **Prompt template:** `Finish: {subject_pronoun} ___ {base_verb} {object}.`
- **Answer label set:** verbs `{ "do", "does" }`; pronouns `{ "I", "he", "she",
  "it" }` (KICD groups `she/he`).
- **Deterministic because:** subject pronoun determines the auxiliary form;
  closed sets.
- **KICD anchor:** G1 `2.3` — "form sentences with the words `do` and `does`
  from a substitution table"; "use the words (`I`, `she/he`, `it`) in sentences".

### P06 — `to have` present form + objective pronoun

- **Grade:** 1 (`3.3.1`/`3.3.2`); G2/G3 continuation.
- **Task shape:** substitution table and gap-fill.
- **Prompt template:** `Finish: {subject} {have|has} ___ {object}.` with the
  pronoun slot filled from the objective set.
- **Answer label set:** verbs `{ "have", "has" }`; objective pronouns
  `{ "me", "her", "him", "it" }` (KICD groups `her/him`).
- **Deterministic because:** subject agreement + fixed pronoun case inventory.
- **KICD anchor:** G1 `3.3` — "use the present form of the verb 'to have'
  (`have`, `has`) from a substitution table"; "use the objective pronouns
  (`me`, `her/him`, `it`) in varied contexts".

### P07 — Verb-form identification and tense transformation

- **Grade:** 1 (simple past), 2 (past continuous), 3 (future), 5 (future time),
  7 (regular/irregular + simple present/past), 8 (simple present/past), 9
  (present/past perfect).
- **Task shape:** underline the verb, assign a tense label, change a verb to the
  target tense, complete a sentence with the correct form.
- **Prompt template:**
  - `Label the verb: {sentence}` → tense tag
  - `Change to {target_tense}: {base_verb}` → inflected form
  - `Finish with the right form: {subject} ___ {context}.`
- **Answer label set (machine-facing):** `{ "simple present", "simple past",
  "future", "present continuous", "past continuous", "present perfect", "past
  perfect" }`, restricted per grade to KICD's taught subset; inflection labels
  `{ "-ing", "-ed", "-d", "-ied", "irregular" }` from G7's grouping by endings.
- **Deterministic because:** tense is a function of the finite verb form and
  explicit time context; the verb pool is closed so inflections are regular or
  listed irregulars. G7 asks to "identify and group verbs with similar endings
  such as `-ing, -ed, -ied, -d`" and "complete sentences using the correct tense
  of the given verbs".
- **KICD anchor:** G1 `7.3 Simple Past`; G2 `4.3 Simple Past`, `6.3 Past
  Continuous`; G3 `6.3 Future Tense`; G5 `7.3.1.1 Future Time using will/shall`;
  G7 `3.3.1`, `4.3.1`; G8 `4.3.1`; G9 `4.3.1 Present/Past Perfect`.
- **Generation note:** for G5 future time, the sub-inventory is `{ "will",
  "shall" }` — a separate closed binary frame ("Make sentences from a
  substitution table"; "Answer questions on future time using will/shall").

### P08 — Adverb classification and gap-fill

- **Grade:** 1 (place), 2 (time), 3 (manner), 5 (manner/time/place/frequency),
  7 (time/place/manner), 8 (frequency/degree), 9 (comparison of adverbs).
- **Task shape:** list adverbs from a text, categorise from a word list into
  columns, fill blanks with an appropriate adverb, substitution-table
  categorisation.
- **Prompt template:** `Which kind of adverb is {adverb}?` or `Fill:
  {sentence_with_blank}` with adverb drawn from a fixed pool.
- **Answer label set:** `{ "manner", "time", "place", "frequency", "degree" }`
  (union of KICD grades; per-grade subset is declared in the lesson).
  Comparison extension (G9): `{ "positive", "comparative", "superlative" }`.
- **Deterministic because:** each adverb token has exactly one category in the
  fixed pool (e.g. `quickly`→manner, `yesterday`→time, `here`→place,
  `often`→frequency, `very`→degree); KICD explicitly asks learners to
  "categorise adverbs of time, place and manner from word lists" and (G9) "use
  substitution tables to categorise adverbs".
- **KICD anchor:** G5 `9.3.1.1`; G7 adverbs section ("categorise adverbs …");
  G8 `6.3.1/11.3.1/12.3.1 Adverbs`; G9 `6.3.1 Comparison of adverbs`.

### P09 — Conjunction gap-fill / sentence joining

- **Grade:** 1 (conjunctions exposure), 2 (conjunctions), 3 (coordinating), 5
  (`10.3.1.1`), 7 (`and, but, or`), 8 (subordinating: `because, that, when,
  since`), 9 (correlative).
- **Task shape:** fill blanks, make sentences from a substitution table, join two
  simple sentences with a conjunction.
- **Prompt template:** `Join: {clause_A} ___ {clause_B}.` or `Fill:
  {sentence_with_blank}`.
- **Answer label set (exact per KICD):**
  - G5: `{ "and", "but", "or", "because", "since", "also", "for", "yet" }`
  - G7: `{ "and", "but", "or" }`
  - G8: `{ "because", "that", "when", "since" }` (subordinating set in that
    theme)
  - G9 correlative: `{ "both…and", "not only…but also", "neither…nor",
    "either…or" }`
- **Deterministic because:** the semantic relation between two fixed clauses
  (addition / contrast / cause / time / correlation) selects exactly one
  conjunction from the declared set; KICD prescribes "Fill blank spaces using
  conjunctions" and "Make sentences from a substitution table".
- **KICD anchor:** G5 `10.3.1.1 Conjunctions and, but, or, because, for, since,
  also, for, yet`; G7 `9.3.1`; G8 `9.3.1`; G9 `9.3.1 Conjunctions: Correlative`.

### P10 — Preposition gap-fill and matching

- **Grade:** 1 (`10.3 Simple Prepositions`), 2 (`10.3`), 3 (`10.3`), 5
  (`13.2.1.2`), 7 (`prepositions`), 8 (`8.3.1 Simple prepositions`), 9
  (`8.3.1 Complex prepositions`).
- **Task shape:** fill gaps, match preposition to picture/word, underline
  prepositions by category, crossword completion.
- **Prompt template:** `Fill: {sentence_with_blank}` with the preposition drawn
  from the declared category set.
- **Answer label set (per grade, exact where KICD lists them):**
  - G1: `{ "in", "on", "under", "between", "behind", "outside" }`
  - G5: time `{ "in", "on", "at" }`; place `{ "in", "on", "at" }`; direction
    `{ "into", "towards", "to", "through" }`
  - G7 simple set (e.g. `in, on, at, between, …` — declaration is local to the
    lesson's word pool)
  - G8 position/time/place set; G9 complex set (e.g. `in spite of`, `because of`,
    `in front of`).
- **Deterministic because:** the spatial/temporal relation encoded by the
  prompt maps to one member of a closed, declared inventory; KICD explicitly
  lists the G5 sets and asks learners to "Underline prepositions of time,
  direction and place in sample sentences" and "Construct sentences using
  prepositions".
- **KICD anchor:** G1 `10.3`; G5 `13.2.1.2`; G7 `prepositions`; G8 `8.3.1`;
  G9 `8.3.1`.

### P11 — Substitution-table / completion-table sentence generation (general)

- **Grade:** 1, 5, 7, 8, 9 (recurring core format).
- **Task shape:** a table with 2–4 columns; the learner picks one cell per
  column to build a single well-formed sentence; a *completion table* leaves
  selected cells blank.
- **Prompt template:** `Build one sentence from: [{col_1}] [{col_2}] [{col_3}].`
  Output is the concatenation under the table's grammar.
- **Answer label set:** not a flat enumeration — the label set is the Cartesian
  product of the declared column inventories, and the *target string* for any
  chosen row combination is uniquely determined by the table. Each column is
  itself a closed set from P01–P10 (determiners, pronouns, tense forms,
  conjunctions, adverbs).
- **Deterministic because:** the table is a tiny context-free grammar; every
  row yields exactly one grammatical output, so scoring is exact match and
  novelty is measured as unseen row combinations.
- **KICD anchor:** named repeatedly — G1 ("from a substitution table"), G5
  (determiners, `too…to`, future, adverbs, conjunctions), G7 (simple sentences,
  pronouns, conjunctions, prepositions), G8 (compound nouns, pronouns), G9
  (complex sentences, adverbs).
- **Generation note:** this is the highest-leverage wrapper: most other patterns
  can be embedded as a column.

### P12 — Sentence-type identification and labelling

- **Grade:** 7 (simple sentences), 8 (compound sentences; interrogative
  sentences), 9 (complex sentences; imperative & exclamatory), with legacy
  Forms 1–4 covering declarative/affirmative, negative, interrogative,
  imperative, exclamatory.
- **Task shape:** pick out sentences of a given type from a text, underline and
  label main/subordinate clauses, label sentence types in a text, transform a
  disjointed sentence into a well-formed one.
- **Prompt template:** `Label the sentence type: {sentence}.`
- **Answer label set:** structural `{ "simple", "compound", "complex" }`;
  functional `{ "declarative", "affirmative", "negative", "interrogative",
  "imperative", "exclamatory" }`. Use one axis per lesson (never mix axes in a
  single label set).
- **Deterministic because:** structural type is a function of independent-clause
  count and the presence of a subordinating conjunction (both countable in the
  string); functional type is fixed by terminal punctuation and subject/auxiliary
  inversion. G9 asks learners to "underline and label main and subordinate
  clauses" and "identify and label sentence types in a given text".
- **KICD anchor:** G7 `13.3.1 Simple Sentences` ("identify simple sentences …
  complete a substitution table featuring simple sentences"); G8 `13.3.1
  Compound Sentences`, `15.3.1 Interrogative Sentences`; G9 `13.3.1 Complex
  Sentences`, `15.3.1 Imperative – commands, requests / Exclamatory`.

### P13 — Active ↔ passive voice transformation

- **Grade:** 8 (`14.3.1`); topic also in legacy Forms 1–4 (Form 2).
- **Task shape:** underline active/passive sentences, change active→passive and
  passive→active, construct sentences in either voice.
- **Prompt template:** `Change to {target_voice}: {simple_sentence}.` or
  `Label the voice: {sentence}.`
- **Answer label set:** identification `{ "active", "passive" }`; transformation
  output is the uniquely determined `be + past participle` realisation.
- **Deterministic because:** voice is determined by whether the grammatical
  subject is the doer or receiver, and the transformation is a fixed syntactic
  rule (`object → subject`, `be` agrees with new subject, verb → past participle,
  optional `by`-phrase). G8's exact activities: "underline active and passive
  sentences", "change simple sentences from active to passive voice and vice
  versa".
- **KICD anchor:** G8 `14.3.1 Sentences: Active and Passive Voice` (2 lessons).

### P14 — Direct ↔ indirect (reported) speech

- **Grade:** 9 (`14.3.1`); legacy Forms 1–4 (Form 3).
- **Task shape:** convert direct to indirect and vice versa, insert quotation
  punctuation, rewrite reported questions.
- **Prompt template:** `Report this: {quoted_sentence}.` / `Insert the missing
  punctuation: {sentence}.`
- **Answer label set:** transformation output plus a closed punctuation span
  inventory `{ '"…"', ",", "." }` and backshift tags for pronoun/time/place
  changes.
- **Deterministic because:** pronoun, tense, time/place backshift and question
  framing follow fixed rules; punctuation placement is rule-based. G9 asks
  learners to "convert sentences written in direct speech into indirect speech
  and vice versa" and "insert the correct punctuation marks in sentences to mark
  direct speech".
- **KICD anchor:** G9 `14.3.1 Sentences – Direct and Indirect Speech`.

### P15 — Punctuation and capitalization correction

- **Grade:** 1 (capital letters, full stop, question mark), 3 (commas, capitals,
  full stop, question mark, exclamation, quotations), 5 (commas, double quotation
  marks), 8 (punctuation marks), 9 (bracket, double quotes; capitalization,
  commas, full stop, paragraphing).
- **Task shape:** circle/pick the item needing a capital or mark; insert the
  correct mark; rewrite an unpunctuated text with correct punctuation.
- **Prompt template:** `Add the missing mark: {unpunctuated_sentence}.` /
  `Which word needs a capital? {sentence}.` /
  `Punctuate: {short_text}`.
- **Answer label set:** `{ ".", "?", "!", ",", '"', "'", "(", ")", ";", ":",
  "-" }` with a per-grade declared subset; capitalization is a binary per-token
  tag `{ "capital", "small" }`.
- **Deterministic because:** final mark is fixed by sentence function; commas and
  quotation marks have single structurally determined positions in a fixed
  template; capitalization rules (sentence start, proper names, `I`) are local
  and closed. KICD G1: "circle the words with capital letters", "write short
  sentences and use capital letters and the full stop appropriately"; G5:
  "Complete sentences using double quotation marks and commas"; "write the text
  with the correct punctuation marks".
- **KICD anchor:** G1 `9.4.1 Punctuation`, theme 10 `Writing`; G3 punctuation
  sub-strands; G5 `7.4.1.1`, `9.4.1`; G9 `Punctuation`, `Mechanics of writing`.

### P16 — Word-class identification / underlining / categorising

- **Grade:** 5, 7, 8, 9 explicitly (G1–3 only implicitly, no labels shown).
- **Task shape:** pick out / underline / list / categorise words of a class from
  a text or word list; fill gaps with a word of a given class.
- **Prompt template:** `Which word is a {class}? {sentence}` or `Underline the
  {class} in: {sentence}.`
- **Answer label set (union, declared subset per lesson):**
  `{ "noun", "pronoun", "verb", "adjective", "adverb", "preposition",
  "conjunction", "interjection", "determiner", "article", "numeral",
  "ordinal" }`
  plus the extended sub-classes KICD names: compound nouns, collective nouns,
  indefinite pronouns, reflexive pronouns, personal/possessive pronouns,
  relative/interrogative pronouns, primary auxiliaries, modal verbs, phrasal
  verbs.
- **Deterministic because:** with a fixed lexicon where each token has one
  intended class and a closed tag set, identification is exact tag lookup; KICD
  repeatedly prescribes it ("Identify and list adverbs", "Identify and underline
  nouns which only occur in singular or plural", "identify indefinite and
  reflexive pronouns", "word classes: Nouns, Pronouns, Verbs, Adjectives,
  Conjunctions").
- **KICD anchor:** G5 `12.3.1`, `9.3.1`; G7 `word classes`; G8
  `1.3.1/2.3.1/3.3.1/7.3.1`; G9 `Grammar Word classes (Nouns, Pronouns, Verbs,
  Adjectives, Conjunctions)`.

### P17 — Noun number: singular/plural and irregular plurals

- **Grade:** 1 (singular/plurals), 2 (irregular noun plurals), 3 (irregular
  singular/plural), 5 (nouns only singular or plural), 8 (compound nouns).
- **Task shape:** change a noun to the target number, pick the plural form, fill
  gaps, form plurals of compound nouns from a completion table.
- **Prompt template:** `Give the {singular|plural} of: {noun}.`
- **Answer label set:** `{ "singular", "plural" }`; output is the inflected noun
  from a fixed lexicon (regular `-s/-es` and a declared irregular list).
- **Deterministic because:** each noun's two forms are listed in the closed
  lexicon; KICD names specific pools such as `news, dirt, waste, rubbish` for
  nouns that only occur in one number.
- **KICD anchor:** G1 `4.3`; G2 `5.3 Irregular noun plurals`; G3 `5.3`; G5
  `12.3.1 Nouns which only Occur in Singular or Plural`; G8 `1.3.1 Compound
  Nouns`.

### P18 — Common vs proper nouns

- **Grade:** 1 (`9.3.1`).
- **Task shape:** classify a name/noun as common or proper; fill blank spaces
  with a naming word; match names to pictures.
- **Prompt template:** `Is {token} a name or a thing?` → label; or `Fill: ___
  is my friend.` with a name from the closed pool.
- **Answer label set:** `{ "common", "proper" }`.
- **Deterministic because:** proper nouns are the listed names of people/places
  and carry initial capitalisation; common nouns are the listed object words.
- **KICD anchor:** G1 `9.3.1 Nouns: Common and Proper Nouns`; G1 `9.4.1` asks
  learners to write names and "capitalise the initial letters".

### P19 — Yes/No questions with modals

- **Grade:** 1 (`13.3`).
- **Task shape:** form a yes/no question from a statement using a closed modal
  set; choose the correct question opener.
- **Prompt template:** `Make a question: {statement} → ___ {subject} {verb}?`
- **Answer label set:** `{ "can", "may", "will" }`.
- **Deterministic because:** the modal is chosen from a three-member set and the
  question frame is fixed.
- **KICD anchor:** G1 `13.3 Language Use: Yes/No Questions (with can, may,
  will)`.

### P20 — Interjection identification by emotion category

- **Grade:** 1 (surprise), 2 (joy), 3 (displeasure).
- **Task shape:** pick out interjections from a text, match to the emotion, use
  one in a sentence.
- **Prompt template:** `Which interjection shows {surprise|joy|displeasure}?
  {sentence}.`
- **Answer label set:** interjection tokens from a closed per-emotion pool, e.g.
  `{ "oh!", "wow!" }` for surprise; category labels `{ "surprise", "joy",
  "displeasure" }`.
- **Deterministic because:** KICD assigns each interjection family to one
  emotion category and the pool is fixed; no subjective reading is needed.
- **KICD anchor:** G1 `15.3 Interjections of Surprise`; G2 `15.3 Interjections of
  Joy`; G3 `15.3 Interjections of Displeasure`.

### P21 — Fixed language patterns (`too…to/for`, `must/should` + adverbial)

- **Grade:** 5 (`3.3.1`).
- **Task shape:** build sentences from a substitution table; fill blanks with
  the correct pattern.
- **Prompt template:** `Finish: The {noun} is too ___ for {name} to ___.` /
  `Finish: We ___ {verb} {adverbial}.`
- **Answer label set:** frame labels `{ "too…to", "too…for", "must", "should" }`
  plus the slot fillers from closed noun/verb/adverbial pools.
- **Deterministic because:** the frame is fixed and each blank has exactly one
  admissible filler from its declared slot inventory.
- **KICD anchor:** G5 `3.3.1 Language Pattern: Use of too…to/for; Use of
  Must/Should with an Adverb/Adverbial` — "Make sentences … from a substitution
  table"; "Fill blank spaces in sentences using the patterns".

### P22 — Compound-noun formation and pluralisation

- **Grade:** 8 (`1.3.1`).
- **Task shape:** combine words into separate or hyphenated compound nouns; form
  their plurals from a completion table; use them in substitution-table
  sentences.
- **Prompt template:** `Combine: {word_1} + {word_2} → {compound_noun}.` /
  `Give the plural of {compound_noun}.`
- **Answer label set:** spelling labels `{ "separate", "hyphenated" }`; the
  output noun is drawn from a fixed lexicon of taught compounds; plural label
  `{ "plural" }` with head-noun `-s/-es`.
- **Deterministic because:** the compound's written form and its plural are
  listed in the closed lexicon; combination is a fixed concatenation rule.
- **KICD anchor:** G8 `1.3.1 Word classes – compound Nouns` — "form separate and
  hyphenated compound nouns by combining two or more words"; "form plurals of
  compound nouns from a completion table".

### P23 — Crossword / word-puzzle completion (support format, lower priority)

- **Grade:** 7, 8, 9 (recurring "fill in crossword puzzles using …").
- **Task shape:** fill a constrained grid from a closed word inventory.
- **Prompt template:** `Fill the grid: {clue} → {answer_word}.`
- **Answer label set:** the lesson's closed word pool (e.g. adverbs,
  prepositions, verbs, gender-neutral words).
- **Deterministic because:** each clue+length pattern has a unique solution in
  the declared pool — a constraint-satisfaction check, not subjective judgement.
- **KICD anchor:** G7 "fill in crossword puzzles using verbs and their tenses";
  G8 "fill in crossword puzzles" (adverbs/prepositions); G9 "fill in a crossword
  puzzle featuring gender neutral words/phrases".
- **Recommendation:** keep as an optional wrapper; it adds little grammatical
  generalisation over P08/P09/P10.

---

## Consolidated label inventories (machine-facing)

These are the closed sets a lesson generator may declare. **Declare the subset per
lesson**; do not assume all members are taught at one grade.

| Family | Label set | First taught |
|---|---|---|
| Articles | `a`, `an`, `the` | G7 (explicit); G1–3 exposure |
| Possessives | `my`, `our`, `your`, `his`, `her`, `their` | G7 |
| Demonstratives | `this`, `that`, `these`, `those` | G1 / G5 |
| `to be` | `am`, `is`, `are` | G1 |
| `to do` / `to have` | `do`,`does` / `have`,`has` | G1 |
| Pronoun case | subjective `I, he, she, it, we, they`; objective `me, him, her, it, us, them` | G1–G3, G7 |
| Tense | simple present, simple past, future, present/past continuous, present/past perfect | G1–G9 |
| Future modals | `will`, `shall` | G5 |
| Verb endings | `-ing`, `-ed`, `-d`, `-ied`, irregular | G7 |
| Adverb kinds | manner, time, place, frequency, degree | G1–G9 |
| Adverb degree | positive, comparative, superlative | G9 |
| Coordinating conjunctions | `and`, `but`, `or` | G7 (also G3, G5) |
| Causal/additive conjunctions | `because`, `since`, `also`, `for`, `yet` | G5, G8 |
| Correlative conjunctions | `both…and`, `not only…but also`, `neither…nor`, `either…or` | G9 |
| Prepositions | G1 `in,on,under,between,behind,outside`; G5 time/place `in,on,at`, direction `into,towards,to,through`; G9 complex (`in spite of`, `in front of`, …) | G1–G9 |
| Sentence structure | simple, compound, complex | G7–G9 |
| Sentence function | declarative, affirmative, negative, interrogative, imperative, exclamatory | G7–G9 |
| Voice | active, passive | G8 |
| Speech | direct, indirect | G9 |
| Punctuation | `. , ? ! , " ' ( ) ; : -` | G1–G9 |
| Capitalisation | capital, small | G1 |
| Word classes | noun, pronoun, verb, adjective, adverb, preposition, conjunction, interjection, determiner, article, numeral, ordinal | G5–G9 |
| Noun subclasses | common, proper, compound, collective, indefinite, reflexive, personal, possessive, relative, interrogative | G1–G9 |
| Noun number | singular, plural | G1–G8 |
| Patterns | `too…to`, `too…for`, `must`, `should` | G5 |
| Modals (questions) | `can`, `may`, `will` | G1 |
| Interjections | surprise, joy, displeasure (+ token pools) | G1–G3 |

## Recommended implementation order for original lessons

Derived from `REPORT.md` feasibility note and this spec's determinism:

1. **P16 / P08 / P07** — word classes, adverb kinds, tense identification
   (largest label sets, cleanest exact-match scoring).
2. **P15 / P12** — punctuation/capitalization and sentence-type labelling.
3. **P01 / P03 / P04 / P05 / P06** — article/agreement choice with fixed options.
4. **P11 + P09 / P10** — substitution tables embedding conjunctions and
   prepositions, for generative novelty from a closed pool.
5. **P13 / P14** — active↔passive and direct↔indirect transformations (later;
   rule-heavy but high value).
6. Defer comprehension, set texts, stylistic interpretation — not deterministic.

## Guardrails (do not violate)

- Generate all items locally from invented token pools; **never copy PDF items
  verbatim** into a dataset or prompt.
- Keep learner-facing G1–3 prompts free of grammatical terminology (KICD
  constraint); the label name is for the machine-facing target only.
- Keep TRAIN, diagnostics and held-out examination item pools separate; held-out
  failures must never become corrective teaching data.
- Preserve the frozen tokenizer/model/checkpoints; this spec implies no
  architecture or weight change.
- No source, training, config or checkpoint file was modified in producing this
  report.
