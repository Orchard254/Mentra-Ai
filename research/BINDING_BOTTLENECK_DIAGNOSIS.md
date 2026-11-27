# Binding bottleneck: compact diagnosis and refined read-only probe (2026-11-26)

**Status:** read-only synthesis and experiment specification. No training run, no implementation,
no gate change, no promotion. Accepted student `c91a3c2d…` (checkpoint SHA `9595fb7f…e558c`) is
unchanged. This document replaces another training-objective iteration with a decision about where
to look, and supersedes the earlier probe specification in this file. No hosted CI result is
claimed: the reported workflow run for `a301eda` failed before any steps executed, so it provides
no test evidence; verification here is local (`py_compile`, `pytest`).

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

**Conditions (run separately, never pooled).** Familiarity is defined by **actual training-corpus
exposure**, not tokenizer vocabulary: `src/mentra/tokenization/bpe.py:83` encodes every string with
complete byte fallback (`ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]`), so "all tokens are
in the vocabulary" is true of any string and proves nothing about what was learned. "Seen" means the
exact string occurs in an authorized TRAIN corpus used for `c91a3c2d…`; "unseen" means it does not,
verified by an exact-string scan archived with the result. The subject→chain **pairing is unseen in
every condition**.

| Condition | Subject string | Label string | Pairing |
|---|---|---|---|
| Primary | seen in TRAIN | seen in TRAIN | unseen |
| Transfer A | unseen in TRAIN | seen in TRAIN | unseen |
| Transfer B | seen in TRAIN | unseen in TRAIN | unseen |
| Full novelty | unseen in TRAIN | unseen in TRAIN | unseen |

Only the primary condition determines the verdict; the other three are descriptive.

**Primary dataset and pairing rules.** Before running, build the exposure map defined below and
confirm each primary subject and label string occurs in TRAIN while the exact subject→chain pair
does not; record the scan and its result. Subject→chain assignments are
randomised with a fixed, declared seed. Each donor/recipient pair uses the **same passage text and
the same queried group**, differing only in the queried entity, so lexical or positional shortcuts
cannot produce donor-following answers. Token IDs and span positions are printed for every pair and
archived with the result.

**Exposure audit / pairing detection (fixed rule).** Do not rely on guessed text patterns, and do
not assume generated records exist as text files. The accepted checkpoint has no `training_ids`:
its TRAIN exposure is declared by `sources.receipts` (id, SHA-256, split), and the three-hop text
was produced by a generator. Therefore **regenerate** the declared lesson rows from the generator
with a seed proven to reproduce the receipts, accept a row only when its SHA-256 equals the TRAIN
receipt for its ID, and fail closed otherwise. `scripts/binding_exposure_audit.py` implements this
across **all four declared TRAIN sources**: three-hop (1,800 chain rows plus the 300 receipt-present
broken-chain `no` rows; deduplicated `yes` rows were never trained), two-hop (1,800), category
(2,400) and roles (3,000) — 9,300 receipt-verified rows total, all regenerated with seed 27182 and
SHA-matched. Parse every verified row into the full relation rather than one phrase: first
fact `<a> is a young <b>`, second `The <b> is a <c>`, third in any phrasing actually present
(including all three TRAIN forms — `is in`, `belongs to`, `is a member of`), then the query
`Is <a> in the <q> group?` and its answer. The polarity is recorded for the **queried**
superfamily, so normal hard negatives (query `s2` ≠ third fact's `s`) and broken-chain negatives
(third fact about `c2`/`s2`, query `s2`, answer `no`) both give `(a, s2) = no`. Direct category and
two-hop pairs are scanned in the same pass. The map is `(subject, queried superfamily) → set of
polarities`; a candidate is *seen* iff present, and primary candidates must be absent. Report both
presence and polarity so a previously taught negative pair is never treated as novel. Archive the
receipt IDs/SHAs, lesson seed, ledger decision digests, checkpoint SHAs and the map's own SHA.

Measured on `c91a3c2d…`: 82 seen subjects and 662 taught (subject, label) pairs, exposure SHA
`7e1b12025c4b9424c821b33cf907fd0a08c2ddb7a0f54b211f2b1237948a56a5`. Primary-condition subjects are
checked against the audit's `subjects` list, and every candidate pair is checked against all 662
pairs; novelty is established, not assumed.

**Prompt format (fixed).** Every prompt ends with the training record's newline, i.e.
`... Is <subject> in the <superfamily> group?\n` and `... Who chased the <entity>?\n`; the model then
generates the answer line. Without the newline the model emits an empty continuation, which the
parser correctly counts as `malformed` — a first run with that defect yielded 600/600 malformed
answers and an INCONCLUSIVE/insufficient_valid_pairs verdict, and its output was discarded.

**Answer validation (fixed rule).** Each primary query asks `Is <subject> in the <superfamily> group?`
about a label from the closed superfamily vocabulary, and the answer vocabulary for this probe is
`yes` / `no` — this is the binding exam's native closed-set format, not free-label emission. Normalise
a generated answer by casefold, strip and collapse whitespace and surrounding punctuation; accept
only `yes` or `no`, and count anything else as `malformed` (reported separately, never a flip). Donor
and recipient are queried about the **same** superfamily: the recipient belongs to it (baseline
`yes`), the donor does not (its correct answer is `no`). A donor-following flip is therefore
`a0 == 'yes'` and `a1 == 'no'` under this parser. The separate queried-entity control uses its own
entity parser; the two parsers are never mixed.

**Token alignment.** Subject strings can tokenize into different numbers of BPE tokens. For the
primary condition, restrict to subjects whose queried-subject span tokenizes to the **same number of
tokens** in donor and recipient, patch the full span at identical relative positions, and keep the
rest of the prompt byte-identical. Record token IDs and positions. Spans of unequal length are
excluded from the primary verdict (they may be reported only as a separate descriptive condition).
The same patching implementation is used for the primary test and the control.

**Token specification.** The subject occurs twice: once in the passage and once in the query after
the passage. A causal Transformer lets the query occurrence attend to the chain facts; the passage
occurrence cannot. Patch **the query-subject token span** (exact token_ids recorded and printed for
audit), at each layer L in turn. Because donor and recipient passages are byte-identical, patching
the early passage-subject span is a **no-op sanity control**, not a causal ablation (see controls
below). The final answer-position patch is a **downstream
readout control only**: donor activations there can transfer the donor's answer distribution without
showing that a relation was represented earlier; it is never evidence for the coordination branch.

**Method.** Frozen `c91a3c2d…`, forward hooks, activation interchange between a donor passage whose
queried subject belongs to chain A and a recipient whose queried subject belongs to chain B.
Measure whether the model's answer follows the donor's chain. No weight update, no new module,
default `sample()` inference unchanged.

**Hook location.** Patch the **complete residual-stream output of block L, immediately after block L
and before block L+1**, via a forward hook on that block's output. Record the layer index, every
patched token position and its token ID. No attention-head or sub-layer output is patched.

**Metric (fixed before running).** For a validated pair, let `a0` be the unpatched answer, `a1` the
patched answer and `d` the donor chain. A **donor-following flip** occurs when `a0` names the
recipient chain and `a1` names `d`. The flip rate is `flips / N_valid`, where `N_valid` counts only
pairs whose unpatched answer was correct for the recipient chain; pairs with an incorrect unpatched
answer are excluded from both numerator and denominator and reported separately as
`baseline_incorrect`, never counted as flips. Report per layer: unpatched (baseline) accuracy over
all pairs, patched accuracy over the same all-pairs set, the paired change, and the flip rate over
`N_valid`.

**Minimum valid sample.** Preregister `N_valid ≥ 60` donor/recipient pairs per layer for the primary
condition. Report `N_valid` and its denominator for every layer. A layer with fewer than 60 valid
pairs is excluded from `M`; if no layer reaches 60, the result is **INCONCLUSIVE** with reason
`insufficient_valid_pairs` — not a positive or negative finding.

**Operational queried-entity control (not grammatical-subject binding).** Use the accepted
student's existing agent/patient role behaviour (reported at 1.000 on unseen combinations in
`V2_LEARNING_REPORT.md` and `technical-adjudication/DECISION_RECORD.md`). Each pair uses two valid
matched examples with the **same queried patient X** and different agents: recipient
`The A chased the X. Who chased the X?` → `The A.`; donor `The B chased the X. Who chased the X?`
→ `The B.`. Patch the queried-patient span from donor into recipient; the expected transfer is that
the answered agent changes from A to B. Both questions are valid for their own sentence — a
donor question that asks about an entity the sentence never places in that role is not used. This
amends the earlier wording: the operation is a **queried-entity/role transfer** control, not
grammatical-subject binding, and the matched examples differ in the agent rather than in the
queried entity. The gate is ≥0.90 donor-agent flips at **some** layer (not every layer), with a
**minimum of 20 baseline-correct pairs** at that layer; the actual denominator is reported and a
control passing on fewer pairs is invalid. The primary binding test and this control use the
**same patching implementation**. The 1.000 *linear identity probe* is a representation control,
not validation of this patching procedure.

**Additional controls, all fixed before running:**
- Sham patch: replace the queried-subject span with its own activation → flip rate ≤0.05.
- Passage-subject sanity control: patch the **early passage mention** of the recipient subject with
  that same recipient's captured activation at that position — a true no-op. It is measured
  **separately** and reported as `passage_subject`; it is not part of the verdict.
- Unrelated position: patch a genuine filler token — the first token span whose decoded text, after
  stripping surrounding punctuation and casefolding, is `the` (ByteBPE merges `. The ` and `in the `
  into single tokens, so an exact-token test is invalid). Locate the span independently in donor and
  recipient passages, record both token IDs and positions in `filler_evidence`, and take the donor
  activation from an unrelated passage → flip rate ≤0.10. Both spans must have **equal token length**
  and both must normalise to `the`; misaligned pairs are skipped and the exclusion count is reported
  in `control_counts`. A fixed unexamined position is not an acceptable filler control.
- Unrelated-passage shuffle: patch from an unrelated passage → flip rate ≤0.10.

**Decision rule (primary condition only).** The layer range is fixed to blocks 0–3 (L0–L3), verified
from the accepted checkpoint's own config (`profile=foundation`, `n_layers=4`); this is the full
block range, so no later block is omitted. The final answer-position patch is excluded. Let
`M = max flip rate over valid layers` as defined above, and `M_neg = max flip rate over the same
layers across all negative controls` (sham/no-op, unrelated position, unrelated-passage shuffle).
Mixed layer scores are classified by these single pre-registered maxima, not by a per-layer vote.
The three negative controls must pass at every valid layer (sham/no-op ≤0.05, unrelated position
≤0.10, unrelated-passage shuffle ≤0.10), while the positive control (Amendment 2: source-specific
final-position transfer) need only pass at some valid layer (≥0.90 with ≥20 baseline-correct pairs).
`N_valid ≥ 60` must hold at a valid layer before any verdict applies. A final-position control
validates that location, **not** the queried-subject intervention; the `M ≤ 0.10` branch below must be
read as "no transfer detected through the tested queried-subject patch at L0–L3", not as proof that
the student lacks an internal subject-to-chain relation.
- `M ≥ 0.20` **and** `M - M_neg ≥ 0.10` → a usable relation is present and the bottleneck is
  coordination/readout; the next intervention should route that signal, not add another training
  objective. The margin calibrates the positive threshold against the best negative-control score
  at the same layers, so a high layer found by scanning cannot count by itself.
- `M ≤ 0.10` → no usable subject-indexed relation is available to the tested causal path; further
  auxiliary objectives, more steps and larger models are not evidence-supported. Any genuinely
  different learning principle needs a new pre-registration and explicit owner direction.
- Otherwise — including `0.10 < M < 0.20`, `M ≥ 0.20` with `M - M_neg < 0.10`, or no layer reaching
  `N_valid ≥ 60` → **INCONCLUSIVE by pre-registration.** Report the measured numbers; do not
  interpret them after seeing the result, do not shift or widen the bands, and do not treat them as
  weak support for either branch. This line stays closed until a newly pre-registered design exists.
- Any control fails → the instrument is invalid; record the result as uninformative, do not
  reinterpret it as evidence either way.

No threshold is relaxed after the run. No promotion, no change to `c91a3c2d…`, no architecture
change without documented rationale and owner direction.

## Amendment 2 — validated positive control for the main probe (2026-11-27)

The main probe's original queried-entity positive control failed (0 flips / 80 pairs) even though a
separate preregistered investigation validated the patching machinery with a source-specific control
(`BINDING_POSITIVE_CONTROL_RESULT.md`: final-position donor transfers 120/120 at L2/L3, sham and
opposite-answer unrelated donor 0.000; queried-subject transfer 0/120 at every layer).

The main probe is therefore amended **before this run** as follows:
- The positive control is now the validated **source-specific final-position control**: a donor with
  answer `yes` from a minimal three-hop pair, patched at the last prompt-position residual of block
  L; an unrelated donor with answer `no` from a different passage and a sham (own activation) are
  measured as its controls. Gate: ≥0.90 donor-answer flips at some layer with ≥20 pairs, sham ≤0.05,
  unrelated ≤0.10 — identical thresholds to the original control.
- The queried-subject intervention remains the **primary measurement** and is reported descriptively
  alongside the verdict; it is no longer used as the instrument's positive control.
- `N_valid ≥ 60`, layers L0–L3, `M ≥ 0.20`, `M - M_neg ≥ 0.10`, `M ≤ 0.10` and the 0.10–0.20
  inconclusive band are **unchanged**. The nine-exam exposure map and 600-case primary panel are
  unchanged. The failed earlier runs are not reinterpreted.

## 4. Explicitly rejected next steps

Repeating the auxiliary objective with more steps or a different λ; another prompt/tether variant;
increasing model size; changing the accepted checkpoint; weakening any gate. Each is contradicted
by a measured failure above or requires architecture/owner authorization.
