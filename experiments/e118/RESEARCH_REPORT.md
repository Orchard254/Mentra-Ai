# E118 research findings — context-sensitive spelling correction

## Why this is different from E117
E117 used intact reverse text, and could verify candidates with exact reversal (`candidate[::-1] == original`). That verifier independently solves the entire task. E118 instead supplies **two or three plausible known spellings for the same masked string**, and requires context to choose among them. No exact-string inverse verifier can determine whether `reason` or `season` fits `_eason`.

## Pre-training study setup
12 ambiguous masked strings, 21 distinct eligible word identities already in E112's frozen 114-word vocabulary. For each pattern-word pair, six handwritten train sentences, two development, two fresh-paraphrase exam, two new-semantic-cue exam: **150/50/50/50 unique pattern+sentence items**. Every answer appears in training; no claim of a completely new word learned from an unknown spelling. Different sentences use the same mask but have different correct answers. Mask candidate sets are supplied directly through a fixed, hand-specified finite bank; this is a supervised reranking exercise.

Restore actual frozen research checkpoints from E106→E117; 153,952 old parameters per seed including E117 new pointer, E116 detector. All frozen and fingerprint checked before/after; old model outputs unchanged. Train 450 AdamW updates per arm per seed; choose saved checkpoint using only development score. The new lexical neural heads (with and without E112 scores) each have ~87.7k parameters. The text vectorizer vocabulary is fitted to train sentences only, so new cue words cannot be recognized as known semantics by default.

## Results

| Model / control | Paraphrase | New semantic cue |
|---|---:|---:|
| Parent E112 prior only | 72/150 = 48.0% | 72/150 = 48.0% |
| E118 context-only head | **120/150 = 80.0%** | 97/150 = 64.7% |
| E118 context+frozen E112 head | **122/150 = 81.3%** | 96/150 = 64.0% |
| Train-only TF-IDF logistic regression | 39/50 = 78.0% | **34/50 = 68.0%** |
| Context-only head, context shuffled within mask | 65/150 = 43.3% | — |
| Context+E112 head, context shuffled within mask | 65/150 = 43.3% | — |

Train recall: 450/450 in either neural arm. Development performance: 88/150 context-only; 90/150 combined. Heldout 150 scores are **three replicates on the same 50 distinct sentences**; confidence intervals treating them as independent lexical examples would be invalid. Mask-only 48% versus 2-way/3-way constraints is a strong negative control. TF-IDF was fitted only on training inputs and outperformed the neural arm on new semantic cues: **no neural method advantage demonstrated**.

## Actual preserved failures
In saved seed1302, `The w___er raised the championship cup.` predicted `worker` instead of `winner`; `The horticulturist tended the g__den during spring.` predicted `golden` instead of `garden`; `Peer review is an essential part of s__ence.` predicted `silence` instead of `science`. These are *heldout test errors*. The model can also correctly distinguish `The _eason for the accident was still unknown.` → `reason` versus `Autumn is the _eason when leaves fall.` → `season` with the **same masked letters**. All predictions are included in `results/seed_*/report.json`.

## Causal interpretation and limitations
- **Supported:** A newly trained contextual selector beats the frozen E112 mask-only model on new sentences within a limited, already-known word bank. Shuffled contexts substantially reduce accuracy, demonstrating the selector uses the context field. Old checkpoint snapshots remain identical.
- **Not supported:** spontaneous understanding, mastery of grammar, arbitrary missing-letter reconstruction, broader unfamiliar word meanings, or autonomous semantic transfer from earlier frozen weights. E112's prior did not materially help. Distinct contexts share cue words and subject matter, while the new-cue exam drops 17 percentage points.
- **Baselines:** A very ordinary, non-neural TF-IDF logistic regression matches or exceeds the neural selector on this small task, especially unfamiliar cues. Always report it.
- **Evaluation quality:** Sentence contexts and candidate masks were written locally by the experimenter, not protected by an outside sealed examiner. The handcrafted set is 21 words and 12 masks. A closed candidate set plus direct supervision makes this much easier than open-vocabulary word completion.
- **Lineage:** Original authentic E105 checkpoint unavailable. These are the exact saved **E106 surrogate** experimental weights, not Mentra's official persistent Academy learner. All previous research PRs remain unmerged.

## Next meaningful challenge
Explore whether a general relation representation (e.g. noun/action/object associations taught separately) can support **novel masked candidate words and novel cue vocabulary** using independently authored exam data; test against a contextual-only baseline and deliberately ambiguous inputs requiring abstention. Do not just increase training repetitions on these 21 words.

**Decision: positive, bounded contextual disambiguation finding, but negative evidence of cross-skill neural semantic transfer. Remain research-only.**