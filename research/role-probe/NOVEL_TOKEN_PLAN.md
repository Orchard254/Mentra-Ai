# Novel-token role composition — pre-registered, not started

## Evidence chain (all read-only)

1. Frequency-crossed run (`020bcf87…`, rejected) removed the frequent-noun prior
   (0.33→0.02) and lifted unseen-noun role 15%→63.3%, but stalled. Generation trace:
   unfamiliar multi-token nouns snap to nearest known whole word (otter→tree,
   octopus→otieno), while familiar multi-token nouns (nurse, mother) succeed.
2. The frozen tokenizer is byte-BPE; an unfamiliar noun like `otter`=[2882,390],
   `octopus`=[115,823,369,330] must be emitted as a sequence the student has
   never produced in a role answer.
3. **Composition ability still exists**: K1 blending probes on the current accepted
   student (`98cec6c3…`) on unseen syllable pairs: ma+ma→mama ✓, ba+ko→bako ✓,
   so+ni→soni ✓, ti+ru→tipa ✗ (3/4 correct). So the student can compose novel
   token sequences when the task routes through the composition pathway.
4. Therefore the role pathway does not connect to composition. This is the same
   failure shape as every prior task: *information present, wrong pathway/prior
   wins at the decision point* — here at output composition.

## Hypothesis (falsifiable)

If role-answer training includes unfamiliar nouns whose answers are built from
the student's existing byte/syllable vocabulary via the same composition pattern
K1 taught (varied operands, held-out combinations), then the role pathway will
learn to route agent identity through composition and unseen-noun role selection
will improve — without new parameters or architecture.

This is contract §64–77 applied literally: *teach the operation through varied
operands, verify withheld combinations.*

## Design

- Start from `accepted()` (`98cec6c3…`), exact parent lineage, fresh AdamW, frozen
  tokenizer, foundation profile, CPU.
- Build role examples with agent nouns that are **compositions of known parts**
  (e.g. CV-syllable-style or existing word-fragment combinations) disjoint between
  TRAIN and exam. Passage `The {A} chased the {B}. Who chased the {B}?`, answer
  `The {A}.` — the agent is the composed novel token sequence.
- Keep frequency crossing (common patient) from the prior lesson so the prior
  stays suppressed. Full rehearsal of all accepted skills (TRAINING_METHODOLOGY
  coverage contract).
- No new module, no parameter added, no scaling, no reserved domain.

## Gates (fixed before any run)

| Check | Bar |
|---|---:|
| Unseen-noun role selection (held-out composed nouns) | ≥ 95% |
| Patient questions, capital/plural if in scope | ≥ 95% |
| All accepted skills (verify, patient, abstain, passages, facts, construction, paragraph, transformations, word classes, greetings, cue-free, G1–G4) | each ≥ 95% |
| Termination | 1.0 |
| Retention | inside +0.40 |
| Native update, exact parent lineage, accepted student protected | required |

## Decision rule

- Pass → promote via ledger with recorded mechanism.
- Role stays low but guards hold → the composition pathway is not reachable from
  role context with data alone; record negative, do not add parameters.
- Guards degrade → reduce role share; never widen retention.
- Always re-measure the prior and composition probes after training: the mechanism
  must move, not just accuracy.

## Status

Not started. Shares CPU with the running positive-transfer diagnostic. Pre-registered
so gates cannot move after results. Accepted student unchanged.
