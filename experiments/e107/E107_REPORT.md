# Mentra E107 — Learn NOUN/VERB from a small labeled list, freeze previous words

**Status:** completed local exploratory training; noun/verb generalization **NOT DEMONSTRATED**; draft-only, not a promoted Academy skill. Date: 2026-11-14 (EAT).

## User-directed teaching design

- **Teaching data format:** two-column `word,label` CSV, with **18 nouns and 18 verbs**. This directly follows the request to label previously learned words rather than train spelling correction again.
- **Existing learner:** authentic locally saved E106 `frozen_source.pt` + `frozen_head.pt`, three training seeds (1301, 1302, 1303), recognizing 110 pre-trained word identities. **This is not the unavailable E105 checkpoint lineage** and not official Foundation F1–F4 or Academy K0–K2.
- **Freeze:** all **63,181** source/old-recognizer parameters set `requires_grad=False`, excluded from the optimizer; exact SHA256 state fingerprints and old word-identity predictions checked before/after. Exact saved checkpoint file digests are recorded.
- **New lesson:** a separate 5,698-parameter neural POS head receives (a) 64 features from the frozen encoder and (b) 111 output probabilities from the frozen word recognizer. Train **only the new head** for 650 Adam steps per run; freeze the new head when finished; save separate `pos_head.pt`.
- **Splits per source seed:** two preselected fixed split seeds 17 and 29. Each split is stratified into 9 nouns + 9 verbs **labeled training** (18 total), 3 + 3 **development**, 6 + 6 **word-type withheld-label exam**. The exam words were recognized by E106 but **never taught grammatical labels** to the new head.
- **Additional exam:** 10 known English nouns and 10 known English verbs not in the E106 original recognition vocabulary and never in POS teaching. Main and external exams are balanced; source word identities were learned only for the in-vocabulary set.
- **Controlled references:** matched-capacity classifier trained on the *same exact 18 labels* but with a separately initialized, untrained, frozen E106-shaped representation; nearest edit-distance label lookup using only labeled training words; balanced chance reference 50%.
- **Input limitations:** only isolated written word spellings, not definitions, visual references or sentences. Some English words have multiple legitimate grammatical roles; the two-column labels specify an **illustrative chosen sense**, not a universal single correct POS.

## Actual measured results — 3 distinct saved E106 parent models × 2 label splits each

| Test | Neural head | Frozen random features | Nearest labeled-word edit distance | Chance |
|---|---:|---:|---:|---:|
| Taught words | **108/108 = 100%** | — | — | 50% |
| Separate development words | **27/36 = 75.0%** | — | — | 50% |
| Recognized-word POS labels withheld | **40/72 = 55.6%** | 39/72 = 54.2% | 42/72 = 58.3% | 50% |
| Words not previously recognized by E106 | **74/120 = 61.7%** | 61/120 = 50.8% | 81/120 = 67.5% | 50% |

These are **repeated word probes**, not 72 or 120 wholly distinct word types. Five times repeated underlying training-vocabulary words across seeded source/split conditions limit statistical claims; no independent blind exam. **The neural learner did not outperform spelling similarity on either of the two relevant generalization tests.** This is not a valid claim of learned universal noun/verb meaning.

### One actual saved run — source 1301, split 17

- **Correct training recall:** 18/18 including `banana → NOUN`, `hospital → NOUN`, `discover → VERB`, `believe → VERB`.
- **Mistakes on POS-unlabeled but previously recognized words:** `recover` (gold VERB) → NOUN; `recognize` (VERB) → NOUN; `guitar` (NOUN) → VERB; `blanket` (NOUN) → VERB; `capture` (VERB) → NOUN; `combine` (VERB) → NOUN.
- **Mistakes on words unseen by original recognizer:** `apple` (NOUN) → VERB; `calculate` (VERB) → NOUN; `validate` (VERB) → NOUN.
- Held-out score for this particular run 3/12; other runs ranged from 4/12 to 10/12. All are included. No failing seed omitted.

## Why this is a useful negative result

E106 had previously learned *word identity*, not the meaning of a word. Replaying 18 labeled lexical anchors enables label memorization but does not reliably teach a general concept of *noun* or *verb*. Word spelling and letter patterns offer some morphological clues, but do not uniquely determine grammatical class. A single spelling can be both noun and verb depending on context: e.g. "The **paint** is wet" vs "We **paint** the wall"; an isolated-word classifier has **no sentence input** to disambiguate it.

This matches the failure modes observed in earlier research draft PRs [#101/E102](https://github.com/Orchard254/Mentra-Ai/pull/101) and [#102/E103](https://github.com/Orchard254/Mentra-Ai/pull/102): strong recall on taught labels did not produce reliable transfer to unseen forms or contradictory grammatical usage. The numbers are not directly comparable because the datasets and models differ.

**Next hypothesis, not yet executed:** Keep the same frozen word IDs, but teach an additional relational layer from *verified short sentence frames* showing how a word participates as an object/entity or an action, explicitly including words in both roles. Hold out word identities and sentence templates simultaneously, compare with context-only and spelling-only controls, and continue to freeze prior accepted weights. This is likely more informative than further optimizing isolated labels against their withheld set.

## Reproduction and integrity

```bash
python -m pytest -q e107/test_e107_word_pos.py
python e107/e107_word_pos.py --source-root e106/results --output rerun/e107 --steps 650
```

Requirements: PyTorch, pytest. The full downloadable experiment ZIP (linked in conversation) includes the three authentic E106 saved source/recognizer checkpoint pairs, the six separate POS head checkpoints, runnable source, datasets, all predictions and errors, and SHA256 manifest. GitHub contains only source, labels, test code, and reported summary to avoid committing generated binary weights. Checkpoints are loaded with `torch.load(weights_only=True)`, strictly validated, with no silent source reinitialization. The prior source files remain unchanged.

**Local executed verification:** PyTorch 2.10.0+cpu, Python 3.13.5; 6 targeted tests passed; all six E107 training runs completed; full-repository CI not run (GitHub Actions credits exhausted). The later extracted-ZIP reproduction check is separately recorded in `VALIDATION.log`.

## Research disposition

**Freeze integrity: PASS. Taught-label recall: PASS. Noun/verb label generalization: NOT QUALIFIED.** Do not merge into `main`, retroactively change E105 or E106 outcomes, claim independent semantic understanding, or graduate any Academy stage.