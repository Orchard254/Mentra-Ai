# Learning-readiness experiment (prerequisite to the relationship curriculum)

Base source commit: `d6e3e061116a75a52fa04807d04bbce4b4c73489` (main).
Branch: `research/learning-readiness`.
Owner authorization: current session, 2026-11-12.

## Gate mapping

This task **does not graduate a gate**. It produces G01-style engineering
evidence (a native student that really trains on a bounded lesson and answers
unseen inputs) and a prerequisite diagnostic for the relationship curriculum
(G03). G01 and G03 remain ungraduated; nothing here is K0/K1/K2 credit,
promotion or Academy graduation.

## Why this task exists

The relationship curriculum (K2: `SAME` / `POS` comparisons and the routing
lesson) has now produced four documented protocols whose pass rate is
optimistic and whose failures are hard to read from the logs. Before more
relationship teaching is attempted, the harness itself has to be shown to work
on a task that is small enough to be checked by hand.

The readiness probe is therefore **before** the relationship curriculum, not
part of it: one small input-dependent mapping, one native student, one
verifiable oracle, and a classifier that must separate

1. a student that learned the mapping,
2. a student that only memorised the taught examples,
3. a run in which training failed entirely.

A harness that cannot report (3) cannot be trusted to report (1).

## Hypothesis

The native Mentra student, trained from its own initialization on a small
verifiable lesson, can learn one input-dependent mapping, answer it with
correctly terminated (newline-delimited) answers, and be classified correctly
by a readiness verdict that distinguishes successful memorisation from
training failure.

## What is explicitly NOT claimed

- No curriculum mastery, no K0/K1/K2 credit, no Academy graduation, no
  official promotion.
- No claim about symbols outside the readiness alphabet, longer operands,
  natural language, meaning, relations or reasoning.
- No efficiency, transfer, retention or continual-learning claim.
- No claim that a passing readiness run predicts a passing relationship lesson.

## The readiness lesson (data)

- Operation: `NEXT <operand>=` answers the per-symbol successor of the operand
  inside the 16-symbol alphabet `A..P` (`P` wraps to `A`).
- Labels come from one deterministic oracle (`mentra.data.readiness.readiness_oracle`),
  so every answer can be recomputed without a model.
- Data seed 1701. Splits are disjoint by construction and re-checked at build
  time:
  - teaching: 16 single-symbol operands, 32 structured pairs that demonstrate
    every symbol in every position (including the `P -> A` wrap) and 32 further
    random pairs (80 items);
  - public validation: 32 unseen pairs;
  - held-out examination: 64 unseen pairs.
- The examination never contains a taught operand, so reproducing the teaching
  set cannot pass it.
- The teaching set demonstrates every symbol in every position; the
  examination never asks for a rule that was not demonstrated.

## Protocol (preregistered before the final runs)

- Original architecture, unchanged: 2 layers, d_model 64, 4 heads, context 32.
- Fresh student per arm, seed 42, CPU only, 2 threads, deterministic algorithms.
- AdamW, learning rate 0.001, batch size 32, at most 400 optimizer steps,
  public validation checked every 50 steps.
- Checkpoint selection uses the public validation split only. The examination
  is opened once per arm, after training, and never influences selection.

## Arms and preregistered expectations

| arm | what it injects | expected verdict |
|---|---|---|
| `trained` | nothing; ordinary supervised training | `learned_mapping` |
| `untrained` | no optimizer step at all | `failed_training` |
| `no_update` | gradients computed, optimizer step never applied | `failed_training` |
| `shuffled_labels` | taught answers permuted (wrong supervision) | `memorized_only`, never `learned_mapping` |
| `limited_teaching` | only 4 taught operands are taught | `memorized_only` |

A deviation from these expectations is a finding to report, not a threshold to
relax. No threshold, seed or protocol change may follow a run.

## Acceptance criteria (all must hold for a pass)

1. `trained` reaches `learned_mapping`: teaching reproduction >= 0.95 with
   100% terminated answers, held-out examination >= 0.95 with 100% terminated
   answers, examination accuracy above the analytic constant-label control,
   real optimizer steps and a decreased answer loss.
2. `untrained` and `no_update` are reported as `failed_training`, with the
   reason recorded (no optimizer step applied / no parameter change / loss not
   decreased). A run that iterated without ever applying an optimizer update
   must never be reported as anything but a failure.
3. `shuffled_labels` and `limited_teaching` are reported as `memorized_only`:
   the taught examples are reproduced, the held-out examination fails.
4. The model answered the examination once per arm, after training, and the
   examination never informed selection or a threshold. The constant-label
   control is computed analytically from the examination answer key, without
   any model involved.
5. A second identical-protocol reproduction gives the same final weight
   fingerprint for the `trained` arm (reproducibility check, not new evidence).
6. Source, data and checkpoint digests are recorded; no weights are committed.

## Design pilot disclosure (before preregistration)

A throwaway pilot (not repository evidence, different data seed and no
repository file) checked that the candidate mapping is learnable at all in this
budget: with the same architecture and a random split of the same operand
family, the public validation and held-out accuracy were 1.000 by step 100.
The pilot was used only to confirm that the probe is learnable, so that a
failing run would mean a harness problem rather than an impossible task. It
was not used to select thresholds, seeds or the final split.

## Tests required with the change

- Data: oracle correctness, split disjointness, symbol coverage, deterministic
  rebuild.
- Training: real parameter change under `trained`, no parameter change under
  `no_update`, permuted supervision under `shuffled_labels`.
- Evaluation: verdict classification of failed / memorised / learned states,
  constant-label control, fail-closed behaviour on missing measurements.
- Architecture: registry, file-size and naming guards still pass.
- Full suite: `pytest -q`, plus `mentra doctor`.

## Evidence required

- Exact commands, source SHA, environment, exit codes and outputs. The test
  transcript is committed as `research/learning-readiness/tests.txt`.
- `research/learning-readiness/results.json` with per-arm verdicts, scores,
  digests and costs; `REVIEW.md` as the learning report.
- Independent review of the diff and of the recorded evidence before any
  promotion language is used. The first independent pass found two required
  fixes (an applied-optimizer-step count that was really a loop-iteration
  count, and a verdict gate that did not use it); both are fixed here, and the
  review findings are summarised in `REVIEW.md`.

## Cost budget

CPU only, no GPU, no network, no paid service. Five arms, at most 400 steps
each; the whole experiment is expected to finish in a few minutes.
