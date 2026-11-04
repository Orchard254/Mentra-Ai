# Mentra V0.2 — controlled language milestone report

## Question

Can the *existing* V0.1 student weights be improved through additional training so that the model generates grammatical short sentences and predicts held-out byte sequences from a deliberately restricted language?

## Setup

- Student: original **254,592-parameter**, randomly initialized decoder-only Transformer, continued from V0.1 after 20 preliminary training steps.
- Tokenizer: UTF-8 byte values (vocabulary 256).
- Controlled corpus: 8 actors × 12 actions × 6 endings × 3 starts = **1,728 unique sentences**.
- Whole-sentence splits: **1,382 train; 172 validation; 174 test**, shuffled by seed 2026.
- Training: 700 steps, batch size 24, context 64 bytes, AdamW lr 0.001, model seed 42, CPU, two threads.
- Evaluation: 80 fixed overlapping context windows (5,120 byte predictions) per validation/test split; lowest validation-loss checkpoint selected.
- Final test evaluated once, after model selection.

## Observed results

| Measurement | Result |
|---|---:|
| Initial validation loss | 4.3352 |
| Initial validation next-byte accuracy | 26.523% |
| Best validation loss | 0.22545 |
| Best validation next-byte accuracy | 90.762% |
| Best checkpoint step | 600 |
| Final test loss | 0.23202 |
| Final test next-byte accuracy | 90.664% |
| Automated tests | 12 passed |

Generated from best checkpoint (prompt 'The farmer', temperature 0.6):

> The farmer moves the chair in the morning.
> The driver carries the basket after lunch.
> Every day, the student d

The final fragment is truncated at the generation-token limit. Another run prompted with 'The nurse' produced multiple coherent sentences.

## Interpretation and limitations

**Engineering win:** Verified continuation of earlier weights, measurable improvement on held-out combinations, validation-selected checkpoint, working local generation, and reproducible data provenance.

**Not established:** General English competence, understanding, independent reasoning, teacher-guided learning, superiority over a matched-compute baseline, or statistical significance. Splits use the same vocabulary/templates with new combinations; overlapping windows are not independent samples.

**Next:** Introduce teacher-guided examples for one diagnosed weakness with independent verification. Compare against equal-compute fixed-data training. Retain previous checkpoints and track regressions.
