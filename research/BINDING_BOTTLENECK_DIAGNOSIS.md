# Binding bottleneck: compact diagnosis and falsifiable next probe (2026-11-26)

**Status:** read-only synthesis of existing results. No training run, no implementation, no gate
change, no promotion. Accepted student `c91a3c2d…` (checkpoint SHA `9595fb7f…e558c`) is unchanged.
This document replaces another training-objective iteration with a decision about where to look.

## 1. What is already established

| Observation | Evidence |
|---|---|
| Subject identity is perfectly decodable from hidden states | `BINDING_PROBE_RESULT.md`: 1.000 at L0–final on the subject-identity control |
| The probe instrument is healthy | Same probe reaches 1.000 with row-split familiar labels (`HELD_LABEL_AVAILABILITY_PROBE_RESULT.md`, L3/final) |
| Subject→chain binding is **not** encoded in hidden states | `BINDING_PROBE_RESULT.md`: string-disjoint real 0.483–0.511 ≤ shuffle max (0.514–0.519) at every layer, with a working positive control; answer control 0.325–0.436 |
| Equality/label comparison is label-specific, not invariant | `HELD_LABEL_AVAILABILITY_PROBE_RESULT.md`: unseen superfamilies 0.456–0.515 ≤ shuffle max 0.596–0.687, while row-split familiar labels reach 1.000 |
| A frozen-base readout cannot recover binding | `BINDING_READOUT_RESULT.md`: adapter train 0.495, held 0.4917; linear probe on its frozen features 0.604 train / 0.483 held |
| More data/format is not the answer | `BINDING_CAPACITY_RESULT.md`: 16 fixed rows, same strings, 1200 steps → 0.500 fit and 0.500 fresh; `SUBJECT_TETHER_RESULT.md`: tethered 0.4375 vs untethered 0.5125 |
| Direct auxiliary supervision is not the answer | `AUXILIARY_BINDING_RESULT.md`: correct arm 0/3, train 0.125–0.406, held 0.375–0.531, random-label control mean 0.4896 > correct 0.4375 |
| The harness can learn other relations on unseen entities | Accepted three-hop/two-hop/category lessons score 1.000 on sealed unseen nonce entities (`V2_RESEARCH_STATUS.md`) |

## 2. Triage of the three candidate bottlenecks

**Representation — is the individual relation encoded?** Partially. Subject identity is encoded
perfectly, but "this subject belongs to that chain" is not decodable above shuffle at any layer,
even with familiar strings and a probe proven able to read identity. The equality code is also
label-specific rather than invariant. This is the strongest positive finding: a specific piece of
information is missing from the states.

**Coordination — can the network combine subject identity with chain membership?** No evidence that
it can. Repeating the subject in every chain step (`SUBJECT_TETHER_RESULT.md`) and supervising the
subject→chain relation directly at the answer positions (`AUXILIARY_BINDING_RESULT.md`) both fail,
and the latter fails even on its own training rows. So the default computation does not route the
decoded subject identity to the chain-membership fact when producing an answer.

**Readout — can the output mechanism express the result?** Secondary, not primary. The frozen
readout fails, but its own linear probe shows no generalizable binding signal in the states it can
read (`BINDING_READOUT_RESULT.md`): there is nothing to read out. A separate, already-established
output-vocabulary boundary applies to emitting unseen answer strings, but the binding exam uses
closed-set familiar labels, so that boundary does not explain this failure. A residual readout
contributor is plausible — the tether result shows a global yes/no bias — but it is downstream of
the absent signal.

**Best-supported diagnosis:** a **representation/coordination** gap — the network represents who
the subject is but does not form or route a subject-indexed chain-membership relation. Readout and
data volume are not the fundamental blockers. This is why four different interventions (data,
readout, tether, auxiliary loss) failed for the same reason.

## 3. Falsifiable next probe (read-only, proposed — not authorized to run yet)

Goal: distinguish "the relation exists but is not used at inference" (coordination/readout) from
"the relation is never formed" (representation), using a causal test rather than a correlational
probe.

**Method.** On the frozen accepted student, use paired two-chain binding passages with unseen
subjects/labels/phrasings, closed-set answers. For each layer, perform activation interchange
between a donor passage whose queried subject belongs to chain A and a recipient whose queried
subject belongs to chain B. Patch (1) the subject token states, (2) the chain-membership token
states, (3) the final answer-position state. Measure whether the model's answer follows the donor's
chain. No weight update, no new module, default `sample()` inference unchanged.

**Fixed gates and controls, declared before running:**
- Positive control: patching the subject token must change which subject the answer refers to on
  ≥0.90 of pairs at some layer (proves patching can alter this model's behavior).
- Shuffle control: patching random positions / unrelated passages must flip the chain answer on
  ≤0.10 of pairs at every layer.
- Familiar-string control: repeat with familiar superfamilies, since unseen strings lack the
  equality code; this separates label-invariant binding from string memorization.

**Decision rule:**
- If a layer produces donor-following chain flips ≥0.20 while both controls hold, the relation is
  represented and the bottleneck is **coordination/readout**. The next intervention should route
  that existing signal to the answer position, not add another training objective.
- If chain flips stay ≤0.10 at every layer while both controls hold, the bottleneck is
  **representation**: no subject-indexed chain relation exists to route. Further auxiliary
  objectives, more steps and larger models are not evidence-supported; a genuinely different
  learning principle would need a new pre-registration and explicit owner direction.
- If controls fail, the instrument is invalid and the result is uninformative — record it as such.

No threshold is relaxed after the run. No promotion, no change to `c91a3c2d…`, no architecture
change without documented rationale and owner direction.

## 4. Explicitly rejected next steps

Repeating the auxiliary objective with more steps or a different λ; adding another prompt/tether
variant; increasing model size; changing the accepted checkpoint; weakening any gate. Each is
contradicted by a measured failure above or requires architecture/owner authorization.
