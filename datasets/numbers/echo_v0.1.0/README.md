# Numbers-echo experiment dataset (v0.1.0)

**Status:** disposable V2 learning experiment only. Not an accepted curriculum
stage, not K0/F1 certification, and not a sealed final examination.

This dataset tests the teaching idea that the first V2 lesson should be a small,
teacher-led "repeat after me" numbers task before any letter or copy lesson.

## Files

- `documents.jsonl` — 38 original CC0 documents in the canonical V2 provenance
  schema. 15 `letters` TRAIN documents teach single digits and two-digit echoes
  (`numbers-base`); 20 `sentences` TRAIN documents teach three-digit echoes
  (`numbers-sequence`); 3 development documents provide heldout measurement.
- `probes/transfer.jsonl` — 10 hash-pinned, sealed three-digit echo probes on
  orderings never used in TRAIN (`probe_type=transfer`, concept `numbers-sequence`).
- `probes/retention.jsonl` — 10 hash-pinned, sealed two-digit echo probes on
  orderings never used in TRAIN (`probe_type=retention`, concept `numbers-base`).
- `MANIFEST.json` — SHA-256 fingerprints of the three data files.
- `lesson_config.json` — adaptive CLI configuration with the prerequisite graph,
  learner evidence, probe paths/hashes and preregistered thresholds (0.75).

Probe prompts use the same `Question: Repeat after me: …` / `Worked answer:`
format as TRAIN, but with withheld number strings. Probe families are disjoint
from all teaching families. The generator is
`scripts/build_numbers_echo_dataset.py`; the experiment runner is
`scripts/experiment_numbers_echo.py`.

## Experiment and corrected diagnostic (2026-11-16)

A disposable smoke-profile CPU run trained a fresh root on `numbers-base`, then
continued one lesson on `numbers-sequence` from the accepted root weights. No
checkpoint was promoted. Training loss fell from about 8.35 to 0.17, but public
development loss was 6.05 before and 7.31 after continuation, so the run was
**rejected** (`development_did_not_improve`, `retention_failed:letters`).

The first probe version had two measurement defects: the expected answer
repeated the `Worked answer:` marker already present in the prompt, and the only
distractor was `0 0`. That produced a misleading 1.00 choice score. The probes
were corrected to expect only the digits and to use three plausible
one-digit-different distractors per item. The scorer now also extracts the full
answer component and reports a per-item log-probability margin.

`scripts/diagnose_numbers_echo.py` re-scores the **already-trained** checkpoints
with the corrected probes; it does not train or use constrained decoding as its
primary result:

| Metric | Parent | Candidate |
|---|---:|---:|
| transfer first-answer accuracy | 0.00 | 0.00 |
| transfer exact-response accuracy | 0.00 | 0.00 |
| transfer choice accuracy | 0.00 | 0.10 |
| transfer mean correct-vs-distractor logP margin | -2.28 | -6.17 |
| retention choice accuracy | 0.00 | 0.50 |
| retention mean logP margin | -0.92 | -0.22 |

## Interpretation

After correcting the task boundary and using plausible distractors, **there is
no demonstrated learning**: free generation does not produce the digits, and the
correct answer is not ranked above plausible wrong digits on unseen transfer
items. The earlier 1.00 result was a measurement artifact.

`src/mentra/inference/language.py` now suppresses standalone UTF-8 continuation
bytes during greedy decoding. That is a decoding-safety fix only; it removed
invalid replacement characters but did **not** create a learning signal and is
not counted as one.

Do not promote a checkpoint or claim an Academy skill from this experiment.
The next step is a small, diagnostic task/training adjustment with a corrected
scorer, not a claim of success.
