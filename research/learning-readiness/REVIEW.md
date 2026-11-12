# Learning-readiness - learning report

Date: 2026-11-12. Base: `main` @ `d6e3e06`. Branch: `research/learning-readiness`.
Merged: [PR #74](https://github.com/Orchard254/Mentra-Ai/pull/74), `main` @ `30e9afa`.
Contract: [`agents/tasks/READINESS.md`](../../agents/tasks/READINESS.md).
Runner: [`run.py`](run.py). Evidence: [`results.json`](results.json),
[`reproduction.json`](reproduction.json), [`protocol.json`](protocol.json),
[`tests.txt`](tests.txt), [`environment.txt`](environment.txt).

**Gate:** this graduates no gate. It is G01-style engineering evidence and a
prerequisite diagnostic for the relationship curriculum (G03). No curriculum
credit, no promotion, no Academy graduation.

## The question, in plain terms

Before more relationship teaching (`SAME`, `POS1..3`, the routing lesson), we
need to know whether the *harness itself* works. Four relationship protocols have
now produced optimistic pass rates whose failures are hard to read from the
logs. So the readiness question is deliberately small:

> Can the native student learn one small input-dependent mapping, answer it with
> correctly terminated answers, and can we tell a successful lesson apart from a
> run where nothing was learned?

## What was built

One bounded diagnostic, not a curriculum lesson and not part of the relation
curriculum:

- **Task.** `NEXT <operand>=` answers the per-symbol successor of the operand
  over the 16-symbol alphabet `A..P` (`P` wraps to `A`). The answer comes from
  one deterministic oracle, so a reviewer can recompute every label by hand.
- **Data.** Teaching 80 operands (16 single symbols, 32 structured pairs that
  demonstrate every symbol in every position including the wrap, 32 further
  pairs), public validation 32 unseen pairs, held-out examination 64 unseen
  pairs. The splits are disjoint by construction and re-checked at build time;
  every symbol appears in every position of the teaching set, so the
  examination never asks for a rule that was not demonstrated.
- **Student.** The original architecture, unchanged: 2 layers, d_model 64, 4
  heads, context 32, fresh initialization per arm, seed 42, CPU only, 2 threads,
  deterministic algorithms, AdamW lr 0.001, batch 32, 400 steps, public
  validation checked every 50 steps.
- **Selection.** Checkpoint selection uses the public validation split only.
  The model answers the held-out examination once per arm, after training; the
  examination never informs selection or a threshold. The constant-label
  control is computed analytically from the examination answer key, without any
  model involved.

## Results

| arm | what it injects | teaching reproduction | held-out examination | terminated answers | verdict |
|---|---|---|---|---|---|
| `trained` | nothing | 80/80 | **64/64** | 64/64 | `learned_mapping` |
| `untrained` | no optimizer step | 0/80 | 0/64 | 0/64 | `failed_training` |
| `no_update` | gradients computed, step never applied | 0/80 | 0/64 | 0/64 | `failed_training` |
| `shuffled_labels` | taught answers permuted | 80/80 (as taught) | 0/64 | 64/64 | `memorized_only` |
| `limited_teaching` | only 4 operands taught | 4/4 | 0/64 | 64/64 | `memorized_only` |

Measured detail of the `trained` arm: answer loss 5.550 -> 0.006, 28 of 28
parameter tensors changed, 35,966 answer tokens, 400 optimizer steps applied,
4.5 CPU seconds. The best constant-label answer scores 0.0156 on the same
examination - all 64 examination answers are distinct, so a constant student
scores exactly 1/64 - while the trained student scores 64/64. The student is
answering from its input, not from a constant.

The training record separates the loss of the **selected** checkpoint
(`selected_answer_loss`) from the loss of the **last** loop iteration
(`final_answer_loss`), because for a failing run they differ: the `no_update`
arm selected step 100 (loss 5.5046) and ended on step 400 (loss 5.5527), and
both are recorded. Neither value shows a decrease, so the verdict is
`failed_training` either way.

The three states are what make the experiment useful:

- `learned_mapping` - the taught examples are reproduced **and** the unseen
  examination passes with terminated answers.
- `memorized_only` - the taught examples are reproduced (the student really
  did memorise them) but the unseen examination fails. The `shuffled_labels`
  arm reproduces the *wrong* answers with 100% accuracy, which is why the
  verdict also reports `taught_answers_disagree_with_oracle`.
- `failed_training` - no optimizer step was ever applied, the weights did not
  change, the loss did not fall, or the taught examples were not reproduced at
  all. The `no_update` arm is the decisive one: it ran 400 iterations with a
  live optimizer and applied **zero** optimizer steps, and it ends with the
  *same* weight fingerprint as the untrained student
  (`8387ad246f25a232`), and the harness says `failed_training`.

A harness that cannot report the last row cannot be trusted to report the
first.

## Reproducibility

The whole protocol was run twice into different output folders
(`output/learning-readiness`, `output/learning-readiness-repeat`). The two
runs produced identical source, runner, contract, data and option hashes,
identical verdicts, identical final weight fingerprints and identical
candidate file digests for all five arms ([`reproduction.json`](reproduction.json)
records the compared hashes). A repeated examination is a reproducibility
check, not new independent evidence.

## Independent verification

Two independent agents reviewed this change; neither wrote any of the code.

- **Verifier** (re-execution): re-ran the experiment into a fresh directory
  and got the same five verdicts; its per-arm weight and candidate digests
  matched the committed `results.json` bit for bit, giving **three**
  independent identical runs. It hand-checked all 176 answers against the
  successor oracle, confirmed zero prompt overlap between the three splits,
  confirmed the `no_update` arm computes real gradients (all 28 tensors with
  non-zero gradients) yet changes no weights, and additionally scored the
  trained student on **96 fresh operands** that appear in no split: 96/96
  correct, 100% terminated, constant-label floor 0.0104. Out-of-shape
  three-symbol operands scored 0/96 with 100% termination - the student
  answers in the right format and does not extrapolate beyond what it was
  taught.
- **Reviewer** (adversarial diff review): found no blocker, judged the data
  separation and label integrity sound, and required two fixes, both now
  applied: (1) the step counter recorded loop iterations rather than applied
  optimizer steps, and the verdict did not gate on it - a run with no applied
  optimizer step could in principle have been reported as learned; the counter
  is now `optimizer_steps_applied`, it gates `failed_training`, and it is
  reported separately from `loop_iterations`; (2) the commit claimed test
  results without a recorded transcript - the transcript is now committed as
  [`tests.txt`](tests.txt). It also asked for a gate declaration (added
  above), a recorded comparison of the reproduction hashes (now in
  `reproduction.json`), a runner orchestration test (added), and an alignment
  of the integration test budget with the evidenced 400 steps (aligned).
- A second verification pass on the corrected code confirmed both required
  fixes behave as intended: with a perfect teaching and examination score but
  zero applied optimizer steps the verdict is `failed_training`, and with
  taught answers that disagree with the oracle it is `memorized_only`; the
  same probe against the pre-fix code returned `learned_mapping` in both
  cases, so the gate is demonstrably discriminative. That pass also noted
  that the reported loss was the last loop iteration rather than the selected
  checkpoint's; both are now recorded separately (`selected_answer_loss` and
  `final_answer_loss`) and the verdicts are unchanged.

## Honest limits

- This is an **engineering diagnostic on one tiny mapping**. It is not
  curriculum mastery, not K0/K1/K2 credit and not an Academy graduation. The
  student learned a per-symbol successor over 16 known symbols; nothing here
  shows understanding of meaning, relations, language or reasoning.
- The mapping is easy for this architecture. That is deliberate - the point is
  to validate the harness, not to set a difficulty record. A failing readiness
  run would have meant a harness problem, not an impossible task. The
  independent verifier confirmed the limit from the other side: on
  three-symbol operands, which were never taught, the student scores 0/96
  while still terminating every answer.
- The examination is generated by the same deterministic oracle as the
  teaching data and was **not externally sealed or independently authored**. It
  is a held-out split, not a protected final test.
- One student, one seed, one configuration per arm. There is no multi-seed
  variance estimate and no matched scratch-control comparison here; the
  `untrained` and `no_update` arms are the controls for *failure detection*,
  not for efficiency.
- The control arms use a deliberately small model budget where useful, but the
  headline numbers come from one configuration only.

## Cost

- 5 arms, 1,600 training-loop iterations, **1,200 optimizer steps actually
  applied**, 139,756 answer tokens, ~21 CPU seconds in total, 0 GPU seconds, no
  network, no paid service, no credentials.
- Checkpoints are written outside Git under `output/learning-readiness/`; no
  weights, no `.pt` files and no private data are committed.

## What this enables for the relationship curriculum

The relationship lessons can now be judged with the same instrument: a run is
`learned_mapping`, `memorized_only` or `failed_training`, with the reason
codes attached, instead of a single accuracy number. The routing failures in
the earlier protocols can be re-read with this lens: "memorised the taught
pairs" and "the loss never fell" are now distinguishable states.

What it does **not** do is certify the relation lesson. If the relation
protocols keep failing, the honest reading may be that memorisation is the
ceiling of this student at this scale, and that the next step is a documented
design review rather than another parameter search.

## Preserved and reproducible

- `run.py` - the runner (build, five arms, verdict, evidence).
- `results.json` - per-arm scores, verdicts, digests, losses and costs.
- `reproduction.json` - the identical-protocol reproduction check and the
  hashes it compared.
- `protocol.json` - seeds, options, data audit, gate statement and source,
  runner and contract hashes.
- `tests.txt` - the verification transcript (command, exit code, output tail).
- `train.jsonl`, `validation.jsonl`, `exam.jsonl` - the exact data splits used.
- `environment.txt` - interpreter, library versions, seeds, digests, commands.
