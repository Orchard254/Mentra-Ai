# Character-level assessment — measured starting point (2026-11-30)

Preregistration: implicit in the V1 language track. Raw result:
[`CHARACTER_ASSESSMENT_EVAL_RESULTS.json`](CHARACTER_ASSESSMENT_EVAL_RESULTS.json).
Immutable run: `output/character-assessment/20261130T113243Z-da96a8f7a31a/result.json`.
Read-only; `c91a3c2d…` unchanged (file SHA `9595fb7f88a79612…`).

## Result

| Capability | Cases | Exact match | Example output |
|---|---:|---:|---|
| Lowercase letters (26) | 26 | 0.000 | `a` → `Hello, teacher.` |
| Uppercase letters (26) | 26 | 0.000 | `A` → `Good day, teacher.` |
| Letter copying (8 strings) | 8 | 0.000 | `abc` → `You are welcome.` |
| Root + suffix construction | 8 | 0.000 | `teach` → `The dancer.` |
| Meaning-conditioned generation | 4 | 0.000 | `a person who helps someone learn` → `yes.` |

Every capability scored 0.000.

## What the outputs actually show

The model is not silent. It produces real words and phrases from its training — `teacher`, `The dancer`,
`The uncle`, `Good day`, `I do not` — but none match the requested character, string or word. It
generates memorized fragments rather than the requested output. This is the emission ceiling from
`VOCAB_GENERALIZATION_MAP.md` confirmed on the current checkpoint: the output head does not assign
probability to token sequences it was not trained to produce, even when the input is simple.

## Interpretation

- **Input recognition works.** The model processes letters and words (it was trained on them).
- **Output competence is absent.** It cannot emit a single requested letter, copy a 3-character
  string, or spell a word it knows the meaning of.
- **This is an output-head limitation, not a knowledge limitation.** The same checkpoint scores
  0.9511 on word-formation comprehension and 1.000 on category/two-hop/three-hop exams. It has
  knowledge it cannot express.
- **Character-level generation is a prerequisite, not a shortcut.** The model cannot construct words
  from letters until it learns to emit letters. This must be taught before or alongside morphology.

## Consequence

V1 objective 3 (comprehension and generation) requires explicit character-generation training.
This is a new learning capability, not an architecture change. The accepted checkpoint is unchanged.
No training has been run.
