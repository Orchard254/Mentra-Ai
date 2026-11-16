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

## First experiment result (2026-11-16)

A disposable smoke-profile CPU run trained a fresh root on `numbers-base`, then
continued one lesson on `numbers-sequence` from the accepted root weights:

- training loss fell from about 8.35 to 0.17;
- the continuation's automated development/retention decision was **rejected**
  (`development_did_not_improve`, `retention_failed:letters`);
- **choice accuracy on unseen transfer and retention probes was 1.00/10 for both
  parent and candidate** — the student assigns higher log-likelihood to the
  authored echo than to the control string;
- **full-response exact generation was 0.00/10** — greedy decoding produced
  invalid byte tokens or repeated fragments rather than the answer.

## Interpretation and needed adjustments

This is a distributional learning signal, not mastery. The model ranks the
correct answer above the control on unseen strings, so the association is
present in its probabilities. Free generation is not yet usable: the tiny smoke
BPE leaves untrained byte tokens competitive under greedy argmax, and the answer
format drifts.

Before treating this as a learning result, adjust one of:

1. constrain generation to trained/valid tokens (or otherwise fix decoding) and
   rerun the full-response exact exam; or
2. use target-profile lineage with the frozen 4096-ID tokenizer; or
3. rebuild the task with a shorter, single-token answer format.

Do not promote a checkpoint or claim an Academy skill from this experiment.
