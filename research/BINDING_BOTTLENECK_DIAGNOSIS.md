# Binding bottleneck: compact diagnosis and refined read-only probe (2026-11-26)

**Status:** read-only synthesis and experiment specification. No training run, no implementation,
no gate change, no promotion. Accepted student `c91a3c2d…` (checkpoint SHA `9595fb7f…e558c`) is
unchanged. This document replaces another training-objective iteration with a decision about where
to look, and supersedes the earlier probe specification in this file.

## 1. Established observations, with checkpoint provenance

Probe results must not be attributed to the accepted student unless measured on it.

| Observation | Checkpoint actually measured | Evidence |
|---|---|---|
| Subject identity decodable at 1.000 | **Failed research candidate** `output/subject-binding/seed-27182/step-00002800.pt`, not the accepted student | `BINDING_PROBE_RESULT.md` |
| Subject→chain not linearly decodable above shuffle (0.483–0.511 vs shuffle max 0.514–0.519, all layers) | Same failed research candidate | `BINDING_PROBE_RESULT.md` |
| Probe instrument healthy: row-split familiar labels reach 1.000 | **Accepted** `c91a3c2d…`, frozen | `HELD_LABEL_AVAILABILITY_PROBE_RESULT.md`, L3/final |
| Equality code label-specific: unseen superfamilies 0.456–0.515 ≤ shuffle max 0.596–0.687 | Accepted `c91a3c2d…`, frozen | `HELD_LABEL_AVAILABILITY_PROBE_RESULT.md` |
| Frozen-base readout fails: adapter train 0.495, held 0.4917; linear probe on its features 0.604 train / 0.483 held | Accepted `c91a3c2d…` base, separate opt-in adapter | `BINDING_READOUT_RESULT.md` |
| More data/format ineffective: 16 rows fit 0.500; tethered 0.4375 vs untethered 0.5125 | Scratch / research candidates descended from accepted `c91a3c2d…` | `BINDING_CAPACITY_RESULT.md`, `SUBJECT_TETHER_RESULT.md` |
| Auxiliary supervision ineffective: correct 0/3, train 0.125–0.406, correct mean held 0.4375 < control 0.4896 | Research candidates from accepted `c91a3c2d…` | `AUXILIARY_BINDING_RESULT.md` |
| Harness can learn other closed-set relations on unseen entities | Accepted lineage (three-hop/two-hop/category) | `V2_RESEARCH_STATUS.md` |

**Important qualification.** A failed *linear* probe establishes that the tested feature vectors do
not linearly encode the relation above the shuffle control. It does **not** prove that no nonlinear
or distributed representation exists. The causal experiment below is proposed precisely because
correlational probes cannot settle that question.

## 2. Triage of the three bottlenecks (working hypotheses, not verdicts)

**Representation.** On the failed binding candidate, subject identity is perfectly decodable but
subject→chain is not, and the healthy positive control shows this is not a broken instrument. On the
**accepted** student, the directly measured fact is that the equality code is label-specific rather
than invariant (`HELD_LABEL_AVAILABILITY_PROBE_RESULT.md`). We have **not** directly measured
subject-indexed chain membership on the accepted student. A representation gap is supported as a
working hypothesis on the research candidate, not established for the accepted student.

**Coordination.** No positive evidence. Repeating the subject through the chain
(`SUBJECT_TETHER_RESULT.md`) and directly supervising subject→chain at answer positions
(`AUXILIARY_BINDING_RESULT.md`, which fails even on its own training rows) give no indication that
the model routes a decoded subject identity to a chain-membership fact. These are negative results
about two specific recipes, not a proof that coordination is impossible.

**Readout.** Secondary. The frozen adapter's own linear probe finds no generalizable binding signal
in the states it can read (`BINDING_READOUT_RESULT.md`), so failure there is not primarily an output
mechanism problem. The established output-vocabulary boundary concerns emitting unseen answer
strings, which is not the binding exam's closed-set format. A residual global yes/no bias is visible
in the tether result, but is downstream of the representation question.

**Best-supported working hypothesis:** a representation/coordination gap, which explains why four
distinct interventions failed for the same reason. Whether the accepted student contains a
nonlinear subject-indexed relation that its ordinary answer path cannot use is **open** — that is
the question the next experiment must isolate.

## 3. Refined read-only activation-interchange probe (proposed — not authorised to run)

**Question.** Does the **accepted** network form a subject-indexed relationship internally even
though its ordinary answer-generation pathway cannot use it? This deliberately excludes the
already-known unfamiliar-label comparison failure.

**Conditions (run separately, never pooled):**
1. **Primary — familiar labels, familiar subjects.** Isolates subject→chain binding from novelty.
   This condition alone determines the verdict.
2. **Transfer A — unseen subjects, familiar labels.** Tests subject novelty.
3. **Transfer B — familiar subjects, unseen superfamily labels.** Known label-invariant comparison
   failure; reported descriptively only, never used to decide the primary question.
4. **Full novelty** — both unseen; descriptive only.

**Primary dataset and pairing rules.** "Familiar" means every token of the subject and label spans is
in the frozen tokenizer's trained byte vocabulary — not that the specific subject→chain pair was
seen. Before running, scan the authorized TRAIN corpora used for `c91a3c2d…` and exclude any
candidate subject string or subject→chain pairing that occurs there; record the exclusion result.
Subject→chain assignments are randomised with a fixed, declared seed. Each donor/recipient pair
uses the **same passage text and the same queried group**, differing only in the queried entity;
this prevents lexical or positional shortcuts from producing donor-following answers. Token IDs and
span positions are printed for every pair and archived with the result.

**Token alignment.** Subject strings can tokenize into different numbers of BPE tokens. For the
primary condition, restrict to subjects whose queried-subject span tokenizes to the **same number of
tokens** in donor and recipient, patch the full span at identical relative positions, and keep the
rest of the prompt byte-identical. Record token IDs and positions. Spans of unequal length are
excluded from the primary verdict (they may be reported only as a separate descriptive condition).
The same patching implementation is used for the primary test and the control.

**Token specification.** The subject occurs twice: once in the passage and once in the query after
the passage. A causal Transformer lets the query occurrence attend to the chain facts; the passage
occurrence cannot. Patch **the query-subject token span** (exact token_ids recorded and printed for
audit), at each layer L in turn. Patching the passage-subject span is a separate causal ablation
control expected to produce near-zero chain flips. The final answer-position patch is a **downstream
readout control only**: donor activations there can transfer the donor's answer distribution without
showing that a relation was represented earlier; it is never evidence for the coordination branch.

**Method.** Frozen `c91a3c2d…`, forward hooks, activation interchange between a donor passage whose
queried subject belongs to chain A and a recipient whose queried subject belongs to chain B.
Measure whether the model's answer follows the donor's chain. No weight update, no new module,
default `sample()` inference unchanged.

**Operational queried-entity control (not grammatical-subject binding).** Use the accepted
student's existing agent/patient role behaviour (reported at 1.000 on unseen combinations in
`V2_LEARNING_REPORT.md` and `technical-adjudication/DECISION_RECORD.md`): passages with two
entities, query `Who chased the B?` vs `Who chased the A?`. Here B/A is the **queried patient**, not
the grammatical subject. This control tests whether patching can transfer a queried entity's role;
it is **not** evidence that grammatical-subject binding works. Donor and recipient differ only in
the queried entity, and patching must flip the answered agent to the donor's on **≥0.90** of pairs
at some layer. The primary binding test and this control use the **same patching implementation**.
The 1.000 *linear identity probe* is a representation control, not validation of this patching
procedure; the behavioural flip gate is what validates the instrument.

**Additional controls, all fixed before running:**
- Sham patch: replace the span with its own activation → flip rate ≤0.05.
- Unrelated position: patch a filler/padding token → flip rate ≤0.10.
- Unrelated-passage shuffle: patch from an unrelated passage → flip rate ≤0.10.
- Passage-subject ablation: patch the early subject mention → reported separately; not part of the verdict.

**Decision rule (primary condition only):**
- Donor-following chain flips ≥0.20 at some layer, with all controls passing → a usable relation is
  present and the bottleneck is coordination/readout; the next intervention should route that
  signal, not add another training objective.
- Chain flips ≤0.10 at every layer, with all controls passing → no usable subject-indexed relation
  is available to the causal path; further auxiliary objectives, more steps and larger models are
  not evidence-supported. Any genuinely different learning principle needs a new pre-registration
  and explicit owner direction.
- Chain flips strictly between 0.10 and 0.20 at every layer, with all controls passing →
  **INCONCLUSIVE by pre-registration.** Report the measured number; do not interpret it after
  seeing the result, do not shift or widen the bands, and do not treat it as weak support for either
  branch. This line stays closed until a newly pre-registered design is written.
- Any control fails → the instrument is invalid; record the result as uninformative, do not
  reinterpret it as evidence either way.

No threshold is relaxed after the run. No promotion, no change to `c91a3c2d…`, no architecture
change without documented rationale and owner direction.

## 4. Explicitly rejected next steps

Repeating the auxiliary objective with more steps or a different λ; another prompt/tether variant;
increasing model size; changing the accepted checkpoint; weakening any gate. Each is contradicted
by a measured failure above or requires architecture/owner authorization.
