# Mentra V0.4a — Teacher-authored paraphrase lesson

**Status: not promoted.** This was an assistant-designed lesson, coded and tested on the Mentra student. No live teacher API was called.

## Teacher diagnosis

The V0.3 student answered known questions using \`Who?\` and \`Action?\`, but failed on equivalents. On 12 **validation** sentences, V0.3 scored 0/12 for \`Who acted?\`, 3/12 for \`Who is the person?\`, 0/12 for \`What happened?\` and 0/12 for \`What did they do?\`. This was a diagnostic probe, not a final test.

## Lesson and experiment

- Start from the official V0.3 checkpoint (254,592 parameters; 64-token byte context).
- Training-only sentence pairs receive targeted alternative questions: \`Who acted?\`, \`Who is here?\`, \`What happened?\`, \`What was done?\`, plus rehearsal of original \`Who?\` and \`Action?\`.
- Rehearse original question-answering and earlier language generation.
- Select by held-out source-sentence validation, never final test data.
- Require at least 80% validation accuracy for each original question type; cap language-validation loss increase at 0.15.
- Evaluate new, untrained question wordings only after checkpoint selection.

Training budget: 400 steps maximum, batch size 16, AdamW learning rate 0.0004, seed 51, validate every 100 steps; 10% language rehearsal, 20% original questions, 70% paraphrase questions. CPU.

## What happened

The selected checkpoint was **step 100**. On validation source sentences it reached 100% exact-match for the taught paraphrases \`Who acted?\` and \`What happened?\`; the originals also remained strong (\`Who?\` 12/12; \`Action?\` 11/12). Later checkpoints were **rejected** because the original \`Action?\` skill regressed, down to 5/12 at step 400.

### Transfer to never-trained question wordings on held-out sentences

Some lengthy examples do not fit the 64-byte context, so denominators differ.

| Previously unseen wording | V0.3 | V0.4a selected |
|---|---:|---:|
| \`Name the person:\` | 5/12 | 0/12 |
| \`Who did this?\` | 11/12 | 12/12 |
| \`Describe the deed:\` | 0/8 | 0/8 |
| \`What did they do?\` | 0/10 | 0/10 |
| **Aggregate** | **16/42 (38.1%)** | **12/42 (28.6%)** |

**Conclusion:** Training improved specific prompted forms, but generalization to genuinely unfamiliar question wording did **not** improve. This is a negative result. The official V0.3 student must remain the promoted checkpoint; V0.4a is an experiment only.

Limitations: small synthetic data, shared train/test vocab and grammar, no confidence intervals, no matched-compute fixed-curriculum baseline. The assistant acted as a manual teacher; no high-capability model was called automatically through an API. Next study semantic invariance and training across genuinely diverse question structures.
