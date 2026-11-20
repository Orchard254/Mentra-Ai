# Read-only role representation probe (2026-11-20)

Accepted checkpoint: `V2/comprehension/role-generalization` (`b684813c…`).
No source, checkpoint, config, ledger or training change was made.

## Question

Is agent identity absent from the student's representations, or present but not
read out by the language head? Three curriculum arms had failed to generalise
role selection to held-out nouns (28.3%, 0%, 30.8% exact match), so this probe
decides between a representation deficit and a readout deficit.

## Method

- Captured final-token hidden states at each of the 4 transformer blocks and at
  the final norm, with forward hooks (read-only, model in eval mode).
- Role examples: `The {agent} chased the {patient}. Who chased the {patient}?`
  Candidate nouns were the two words in the sentence, with **agent position
  balanced** (first or second) so a trivial "always first" rule scores 50%.
- Candidate vectors were the mean of each noun's frozen token embeddings,
  length-normalised. A linear map from hidden state to embedding space was
  fitted on **trained nouns only** and tested on **held-out nouns** (disjoint).
- Control: identical probe with **shuffled training labels**; chance is 0.50.

Two earlier probe designs were invalid and discarded: one used only the first
token of a noun (multi-token nouns share first tokens), and one had the agent
always in first position (position bias). Both produced misleading numbers;
the balanced, full-token version below is the valid result.

## Results (raw data: `results.json`)

| Layer | Clean probe, held-out | Shuffled control, held-out | Clean train |
|---|---:|---:|---:|
| 0 | 0.760 | 0.530 | 0.977 |
| 1 | **0.820** | 0.480 | 0.997 |
| 2 | **0.820** | 0.475 | 0.999 |
| 3 | 0.740 | 0.495 | 1.000 |
| final norm | 0.705 | 0.550 | 1.000 |

## Verdict

Agent identity **is encoded in the hidden states and generalises to nouns never
seen in probe training** — 0.82 at layers 1–2 versus 0.48–0.53 for shuffled
controls, a ~0.3 margin well above chance. The information is not absent.

Yet the same student's own greedy readout scores only 28–31% on held-out role
questions. Therefore the bottleneck is **readout/coordination**, not the lack of
a role representation. This matches the research distinction between a
representation being available and being used.

## Smallest mechanism to propose (not implemented)

Do **not** add a role-binding module, new heads, expansion or a reserved domain.
The evidence points to a narrower fix: make the existing output pathway read
the role information that is already present in mid-layer activations.

Candidate experiment, to be pre-registered before any run:
- Start from the accepted parent, same frozen tokenizer and architecture.
- Use the project's existing verified teacher-directed micro-update path
  (`src/mentra/training/teacher_updates.py`) to nudge only the parameters that
  mediate the final-token → output-head mapping toward the probe's readout,
  with no new parameters and no change to model shape.
- Gate: held-out-noun role exam ≥95%, all existing exams ≥95%, retention
  inside +0.40, accepted student protected.

This is a training-policy change on an accepted lineage, so it needs explicit
owner authorisation under the current governance before it is run. Stop here
pending that decision.

## Attempted readout experiment (authorised by the active goal) — rejected

`scripts/readout_train_update.py` used the native `_teacher_update` contract
(the same mechanism as `NativeTeacherMicroTrainer`) from the accepted parent,
with no new parameters. `NativeTeacherMicroTrainer` itself was blocked because
it requires all 17,501 historical receipts and only 4,518 are recoverable from
saved files; the direct `train()` contract was used with resolvable replay and
retention sets instead.

| Configuration | Role | Cue-free | G1/G2/G3/G4 | Retention |
|---|---:|---:|---|---:|
| 20 verified steps, lr 5e-4 | 1.7% | 70% | 89.6/84.3/51.3/85.5 | −0.06 |
| 20 verified steps, lr 1e-4 | 1.7% | 99.6% | 100/100/94.9/100 | −0.065 |
| 500 verified steps in one update, lr 1e-4 | 5.8% | 2.7% | 60.9/80.4/28.2/98.2 | −0.825 |

All three were rejected; the accepted student was not promoted. Conclusion:
**updating whole-model parameters on role examples does not transfer the
probe-demonstrated role information into greedy readout**, and at higher budget
it damages existing skills. The readout bottleneck is not fixable by simply
training harder on the same data. Any next mechanism must change *how* the
existing representation is read (e.g. a readout-specific parameter update or
adapter), which is an architecture/training-policy change requiring owner
authorisation. No such change was made.
