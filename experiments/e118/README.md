# Mentra E118 — contextual missing-letter correction (research)

**Status: experiment completed; frozen parents preserved; not an accepted Academy skill.**

E117's reversal task was reversible: the intact source string contained every correct letter, and an exact string-reversal algorithm solved the problem perfectly. E118 deliberately removes that shortcut. A visible pattern such as `_eason` has **two** compatible spellings, so the input sentence matters:

```text
The _eason for the delay was unclear.          → reason
The rainy _eason has begun.                    → season
The patient drank from a __ttle.               → bottle
The electric __ttle boiled water for tea.      → kettle
```

**Do not infer free-form language understanding**: all answers are drawn from a restricted set of **21 words that E112 had already stored**, grouped into 12 hard-coded wildcard candidate sets, with 2–3 candidates per mask. The new layer receives supervised sentence→word examples. It never generates an arbitrary vocabulary word or recovers a spelling that is impossible to determine from context.

## Reproducible measurements (three real frozen-parent lineages)

Data: 150 supervised train sentences, 50 development, 50 held-out paraphrase sentences, 50 held-out semantic-cue sentences. Same 50 heldout sentences scored with three independently initialized trained heads, so **150 predictions != 150 unique sentences**.

| Approach | 50 paraphrase sentences | 50 unseen-cue contexts |
|---|---:|---:|
| Frozen E112 mask-only memory | 72/150 = 48.0% | 72/150 = 48.0% |
| E118 new text-context neural head | **120/150 = 80.0%** | 97/150 = 64.7% |
| E118 text-context + frozen E112 probabilities | **122/150 = 81.3%** | 96/150 = 64.0% |
| Train-only TF-IDF + logistic regression | **39/50 = 78.0%** | **34/50 = 68.0%** |

Context-shuffled control on paraphrase examples: context-only head 65/150 (43.3%); combined head 65/150 (43.3%). This shows learned sensitivity to sentence text in this small controlled setting. Exact training recall 450/450 in both arms (3 seeds), not evidence of transfer to unfamiliar word meanings.

**Important negative results:** Frozen E112 word-memory scores add almost no value to the new lexical head, which learns to scale them toward zero. The simple TF-IDF baseline is better on genuinely different cue vocabulary. This does not prove that earlier learned *semantic representations* transferred; old E112 primarily supplies a known word bank and mask candidates. Training data/test cases were authored by the same experimenter and are **not independently blind**.

## Freeze audit

Load actual E106 surrogate → E108 POS → E109 reversal → E110 conditional I/O → E111 cloze → E112 known-word memory → E116 native-error detector → E117 corrected-reversal candidate. The **153,952 prior parameters remain read-only per seed**, with unchanged source-weight fingerprints and regression snapshots. The new E118 heads train **87,669** and **87,670** parameters respectively. E114/E115 failed exploratory gates are present in the complete archive, but not loaded for this branch of E118 inference.

## Run the saved models

After extracting the full ZIP from the downloaded artifact, from its root:

```bash
cd mentra_e118
python -m pytest -q test_e118_contextual.py
python e118_predict.py 'Autumn is the _eason when leaves fall.' --seed 1302
python e118_predict.py 'The _eason for the accident was still unknown.' --seed 1302
python e118_predict.py 'The monsoon _eason flooded the fields.' --seed 1302
```

The CLI prints E118's answer, E112's context-free answer, and relative scores for eligible candidates. It requires only the included train-only sentence data and exact saved ancestor checkpoints. Its masks are among 12 declared patterns, not arbitrary input text.

## What the files mean

- `e118_data.py` — all human-authored training, dev, and heldout contexts and masks.
- `e118_contextual_cloze.py` — train/evaluate two new neural heads and two matched controls; frozen checkpoint integrity.
- `e118_predict.py` — saved model inference; no target labels supplied to the model.
- `test_e118_contextual.py` — data split, true optimizer, freeze, swap-context, saved-checkpoint tests.
- `results/seed_*/` — each seed's full predictions, parent fingerprints, trained E118 heads and vectorizer (vectorizer reconstructed on CLI).
- `results/summary.json` — exact aggregate outcomes and per-seed data.
- `TASK.md`, `RESEARCH_REPORT.md` — preregistered plan, assumptions, limitations and verdict.
- `CLEAN_VERIFY_E118.py` — independent extraction checks and one-seed exact rerun.
- The complete ZIP also includes all parent checkpoint files needed to reproduce the result; no external paid services.

**Do not merge into `main`, promote Academy stage, or confuse E106 research surrogate lineage with the original missing E105 checkpoint.** The data are very small, and the model has not learned unrestricted word semantics.