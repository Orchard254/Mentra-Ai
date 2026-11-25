# Pre-registered design: additive subject-conditioned binding readout (2026-11-25, NOT RUN)

Status: **design only**, owner-selected direction. No implementation, no training, no architecture
change to the accepted student. Follows `BINDING_PROBE_RESULT.md` (Branch A: subject identity
decodable 1.000 at every layer, equality code 0.877 > shuffle, but binding at chance even on familiar
strings) and `SUBJECT_BINDING_RESULT.md` (data-only path closed).

## Why a readout, not more data or base retraining
The two ingredients exist separately: the student can identify the queried subject (probe 1.000) and
it has a partially label-invariant equality code (0.877 > shuffle). What is absent is the **binding**
of subject → its own chain. Branch A says the base does not encode this composition. A frozen-base,
additive readout can learn to *route between* the two stated chains using the subject as the query —
without changing the accepted weights (zero forgetting by construction, as in the verified copy
readout `READOUT_ADAPTER_RESULT.md`).

## Cross-domain idea generators (not evidence)
- **Biology (tRNA adapter):** reads a codon at one site and writes an amino acid at another — a
  subject-conditioned adapter reads the subject position and writes its chain's group to the answer.
- **Neuroscience (episodic buffer):** feature binding is a separate operation from feature encoding;
  subject and chain are encoded but not conjoined.
- **Computer science (pointer chasing):** the verified position-addressed readout is a pointer; here
  the pointer target is selected by subject identity rather than by a fixed position.
- **Chemistry (induced fit):** the binding event requires query and key to match, not merely coexist.
The experiment, not the analogy, decides.

## Mechanism (smallest additive change)
A small **neural** module trained on the research binding rows, with the frozen base `c91a3c2d…`:
- **Keys/values:** frozen hidden states from the passage positions (computed by the unmodified base).
- **Query:** the frozen hidden state at the queried subject's position in the question.
- **Operation:** learned attention/pointer over passage positions, producing a binding vector that
  represents the superfamily belonging to the queried subject's chain.
- **Decision:** compare that vector with the frozen state of the queried superfamily (using the
  existing equality representation) and emit the base's own `yes.`/`no.` tokens.
- **Constraint:** no symbolic parsing of the text, no hardcoded answers, no teacher model. The
  module is learned from examples and scored on held-out strings.
- **Artifact:** separate checkpoint with schema/version/SHA, parent `c91a3c2d…`, loaded
  `weights_only=True`; opt-in inference path only. Base SHA and default `sample()` byte-identical.

## FIXED gates (registered before running)
- binding accuracy ≥0.90 on unseen subjects AND labels AND phrasings; yes-recall ≥0.95 and
  no-recall ≥0.95.
- each condition reported separately ≥0.90: block, interleaved, a1first/a2first, question pos0–3
  (review requirement).
- single-chain sanity control ≥0.95; shuffled and constant controls ≤chance+margin.
- base weights SHA and file SHA unchanged; default inference unchanged; full prior-skill battery via
  `diagnose_checkpoint --compare` shows no regression.
- ≥2/3 seeds. One decisive failure stops the line. No promotion, no ledger write.

## Falsification
If a subject-conditioned readout still cannot bind from frozen passage states, the base lacks the
chain features at those positions; the next step would require base-level training — a separate,
explicitly authorized change. Record the negative; do not widen gates or relabel success.

## Governance / decision
Design only. Owner review required before implementation; separate approval before any run.
`c91a3c2d…` frozen, adapter separate, no promotion. Module must live in an owned inference file
(`src/mentra/inference/language.py`) per the 16-domain layout, with tests, not a new top-level source module.
