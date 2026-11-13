# E96 — Test only what we taught

**Exploratory corrected exam. No official Mentra checkpoint changed.**

The previous E96 exam used 30 taught target noun/verb forms but accidentally included **some previously unseen surrounding words**. We separated explicitly supervised skills and reran a narrower examination with **zero words absent from the training vocabulary**.

## What was taught

- Same **480** synthetically constructed labeled training sentences per seed, 120 development sentences, 150 maximum optimization updates.
- Target-only noun/verb condition: labels for the highlighted word.
- All-token condition: above **plus** part-of-speech labels for every word.
- Full-breakdown condition: above **plus** subject/action/object/attribute roles and sentence-frame labels.
- Frozen 26-letter foundation remains unchanged. These are **additional annotations for the same sentences**, not unprompted emerging abilities.

## First audit: can it reproduce the taught skills at all?

| Explicit training task | Training sentence mean | Previous heldout-template mean |
|---|---:|---:|
| Highlighted noun/verb, target-only | 99.3% | 95.2% |
| Every word's POS, all-token | 89.2% | 76.0% |
| Roles, full breakdown | 82.1% | 68.7% |
| Sentence frames, full breakdown | 88.5% | 74.5% |

At a threshold of >=95% on training AND held-out tests **in all five seeds**, none passed. This is because the additional tasks weren't even mastered on their original training sentences.

## Narrower exam: no unseen word forms

We retrained each E96 model **without changing training data or procedure**, then filtered held-out sentences to only tokens already present in training. We balanced **30 nouns + 30 verbs = 60 examples per seed**, five seeds. All test sentences used **new templates**, not training sentences. But each seed's exam contains only **3–6 distinct sentence templates**, so results remain preliminary.

| Explicit target | Five-seed exam average | Seeds >=95% |
|---|---:|---:|
| Noun/verb: target-only labels | 97.3% | 4/5 |
| Noun/verb: all-word POS labels | **98.7%** | **5/5** |
| Per-token POS, all-word model | **79.8%** | 0/5 |
| Subject/action/object roles, full-breakdown model | **69.6%** | 0/5 |
| Whole-sentence frames, full-breakdown model | **86.0%** | 0/5 |

The full-breakdown model also got **98.7%** on the highlighted noun/verb, but this does not validate its other skills.

### Verdict

**Promising only for the intended noun/verb stage.** Do not credit the learner with mastering word-by-word POS, actor/action/object roles or whole-sentence frames yet. Test each skill on its own labels, then teach further rather than advance prematurely.

The learner has not demonstrated open-domain grammatical understanding. This is synthetic supervised training; held-out template evaluation was designed iteratively, not a sealed independent exam. The frozen letter foundation was a **toy experimental model**, not official accepted Mentra F1/F2. No accepted weights have changed.

## Reproduce from repo root

```bash
python experiments/structural_sentence_e96.py --seeds 20261113 20261114 20261115 20261116 20261117 --steps 150 --template-split rotated --output e96_rotated_results.json
python experiments/e96_taught_skills_gate.py e96_rotated_results.json --output e96_taught_skills_audit.json
python experiments/e96_taught_vocabulary_exam.py --output e96_taught_vocabulary_exam.json
python -m pytest tests/experimental/test_structural_sentence_e96.py tests/experimental/test_e96_taught_skills_gate.py tests/experimental/test_e96_taught_vocabulary_exam.py -q
```

**10 focused tests passed locally.** Hosted CI and complete repository tests unverified. Keep this PR draft and unmerged; independently validate a grammar stage before freezing it.
