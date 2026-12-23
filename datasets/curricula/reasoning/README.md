# Mentra Dataset 01 — Six-Phase Reasoning

This is the **single canonical Dataset 01 curriculum** for Mentra V2. Corrections and
expansions are made in place under `datasets/curricula/reasoning/`; do not create
parallel pilots, numbered versions, or context-specific copies.

For new authoring, follow the [Dataset 01 distribution blueprint](DISTRIBUTION_BLUEPRINT.md). Its initial quotas are proposed targets, not training approval.

## Objective and phase order

Train Mentra to produce one complete, ordered response through:

1. Task Analysis (stored under the legacy key `intent_recognition`)
2. Knowledge Check (stored under the legacy key `conceptual_analysis`)
3. Step-by-Step Reasoning (`step_by_step_reasoning`)
4. Comparative Analysis (`comparative_analysis`)
5. Validation (`validation`)
6. Final Output (`final_answer`)

Dataset 02 remains separate and teaches QUEST/metacognition after this reasoning
stage. Dataset 01 does not include confidence calibration, uncertainty recognition,
error detection, self-correction, strategy selection, or reasoning monitoring as
separate objectives.

## Canonical data

- `train/`: 1,664 complete trajectories.
- `development/`: 320 complete trajectories; validation and checkpoint selection only.
- `heldout_test/`: 400 source-document-held-out trajectories; final evaluation only.
- `quarantine/`: 18 incomplete records missing Phase 6; never train on these.
- `quality/`: 32 training-only records queued for factual/content review. These are
  intentionally duplicated by ID from TRAIN and must not be counted as extra examples.
- `manifest.json` and `sha256_manifest.json`: provenance, split integrity, tokenizer
  identity, sequence-length audit and per-file integrity.

The split unit is the source document: 21 TRAIN documents, 4 DEVELOPMENT documents,
and 5 HELD-OUT TEST documents. No source-document overlap exists across these splits.

## Long-context requirement

The intended reasoning context is **8,192 tokens**. The frozen Mentra BPE tokenizer
was used to audit all 2,384 complete trajectories with this serialization:

```text
Question:
{question}

Intent Recognition:
{phase_1}

Conceptual Analysis:
{phase_2}

Step-by-Step Reasoning:
{phase_3}

Comparative Analysis:
{phase_4}

Validation:
{phase_5}

Final Answer:
{phase_6}

```

Results: mean 3,836 tokens; median 3,839; 95th percentile 4,698; 99th percentile
5,295; maximum 6,650; **zero of 2,384 exceed 8,192**. Counts include BOS and EOS.
The maximum observed trajectory has 1,542 tokens of remaining context capacity.

Tokenizer: frozen `mentra-byte-bpe-v2`, vocabulary 4,096,
SHA-256 `f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad`.
Do not refit or replace it. No token IDs or fixed-length windows are stored here;
training tokenizes the complete source trajectories at runtime.

Mentra's Transformer uses RoPE, which can represent dynamic positions, but this alone
does not prove the 8,192-token training path is memory-safe or efficient. The model
configuration, trainer, attention backend and Colab T4 execution path must all support
the full context before the canonical training run. Never silently truncate a phase.

## Training contract

Use teacher-forced supervised next-token learning. Question tokens are context; all six
ordered phase outputs are supervised targets. Replay complete trajectories across
passes; randomize trajectory order but never reorder phases within a trajectory.
Normalize the objective by phase so the long Step-by-Step Reasoning phase does not
swamp the other phases. Report each phase's validation loss separately.

This is supervised learning with repeated exposure, not reinforcement learning. Dataset
structure and loss reduction are not evidence of reasoning mastery; use independent
unfamiliar questions and the sealed test split for evaluation.

## Quality status

Structural integrity, per-shard hashes, phase completeness, unique record IDs and
source-document split isolation have been checked. Factual review remains incomplete;
the 32-record queue is the initial review scope. Educational content in health, legal,
political and other professional domains must not be treated as verified professional
advice.

## Content-diversity audit — before expansion

A content-form audit of the canonical archive found no exact duplicate questions in
TRAIN, DEVELOPMENT or HELD-OUT TEST. However, the question template is highly
concentrated: the phrase **"correct the misconception that"** occurs in 1,579 of
1,664 TRAIN questions, 320 of 320 DEVELOPMENT questions, and 320 of 400 HELD-OUT
questions. This shared phrasing means source-document isolation alone does not
measure transfer across independently varied task forms.

Do not rewrite or move the sealed records after training begins. Expand the canonical
TRAIN corpus with materially different task forms (for example: solve, infer, explain,
interpret evidence, choose and justify a method, debug an argument, plan an investigation,
compare cases, or construct a proof). Keep source documents, questions and solution
structures distinct across splits. Add a separate independently authored transfer set
with prompt templates absent from TRAIN and DEVELOPMENT. Preserve the six-phase
serialization, but do not force every prompt to contain the same misconception clause.

The 32-record factual-review queue is balanced at two records per the 16 principal
domains, but **factual review is still outstanding**. Structural validity must not be
reported as factual verification.


The same audit also found fixed phase-body phrasing. In Intent Recognition, the
phrase **"the objective is"** appears in 1,588/1,664 TRAIN records, 320/320
DEVELOPMENT records and 400/400 HELD-OUT records. In Step-by-Step Reasoning,
**"correcting the misconception"** appears in 727 TRAIN, 160 DEVELOPMENT and
167 HELD-OUT records. These are not duplicate answers, but they are repeated
response templates. New material should vary how intent is articulated and how
reasoning is decomposed, not merely change the subject matter.


## Canonical phase names and legacy storage keys

The canonical phase names are **Task Analysis** and **Knowledge Check** for Phases 1 and 2. The existing corpus stores their content under the historical JSONL keys `intent_recognition` and `conceptual_analysis`. These keys are retained only for compatibility and do not redefine the phase responsibilities. Do not rename the keys in isolation: any schema migration must update records, validators, serializers, trainers, evaluators, manifests and documentation together, then pass compatibility tests. Phases 3–5 use matching canonical keys and labels. Phase 6 retains the historical key `final_answer` and serialized heading `Final Answer`, which map to canonical Phase 6 — Final Output.


**Serialization preservation:** The exact audited token-count template intentionally retains the historical headings `Intent Recognition` and `Conceptual Analysis`. They map to canonical Phase 1 — Task Analysis and Phase 2 — Knowledge Check respectively. The serialized heading `Final Answer` and key `final_answer` map to canonical Phase 6 — Final Output. Do not change these serialized headings or JSONL keys without rerunning the full tokenizer-length audit and coordinating a schema migration across the data, validators, trainer and evaluator.

## Reasoning-operation and evaluation requirements

Structural checks, hashes, phase completeness, unique IDs and split isolation are
necessary but do not prove factual correctness or reasoning quality. Factual review
must be completed; professional-domain educational material must not be presented as
verified professional advice without appropriate evidence and review.

The content must teach reasoning operations, not merely repeat phase headings or a fixed
answer template. Cover correct solutions, deliberate reasoning errors and their correction,
incomplete-information cases, uncertainty, contradictory evidence, competing methods,
multiple valid solutions, conflicting constraints, and tasks where comparison is not useful.
Vary wording, context, domain, difficulty, task form, answer format, and the order in which
information is supplied.

Evaluate phase-level behaviour and end-to-end task outcomes. A correct heading sequence is
not proof of reasoning mastery. Test task/constraint coverage, factual and final-answer
correctness, uncertainty handling, method suitability, comparison quality, error correction,
and independent validation. Hold out problem families, templates, and combinations of
constraints—not just paraphrased questions. Keep source/problem families isolated across
TRAIN, DEVELOPMENT, and SEALED. Freeze the candidate and evaluation protocol before opening
SEALED; use DEVELOPMENT for model selection and SEALED only for final diagnostic evaluation.
Compare against the appropriate baseline on the same held-out tasks and report regressions as
well as improvements.

Expand the canonical corpus in place with materially varied task forms, such as solve,
infer, explain, interpret evidence, choose and justify a method, debug an argument,
plan an investigation, compare cases and construct a proof. Keep source documents,
questions and solution structures distinct across splits. Include independently
authored transfer prompts whose templates are absent from TRAIN and DEVELOPMENT.
Do not make every question follow one misconception template.

## Latest read-only archive reinspection — 2026-12-23

The current archive was inspected without changing any shard, manifest, key, or label.

- All 47 JSONL shards match the SHA-256 inventory.
- The three complete splits contain 2,384 trajectories. The full-corpus token audit
  remains: mean 3,836, median 3,839, 95th percentile 4,698, 99th percentile
  5,295, maximum 6,650, and zero trajectories above 8,192 tokens.
- The exact question phrase "correct the misconception that" appears in
  1,579/1,664 TRAIN questions (94.9%), 320/320 DEVELOPMENT questions (100%), and
  320/400 HELD-OUT questions (80%). Unique question strings therefore do not
  demonstrate template-level transfer.
- The archive's current domain labels cover 19 TRAIN domains, 16 DEVELOPMENT
  domains and 16 HELD-OUT domains. Three English-language subdomains—adverbs,
  past tense/verb forms, and synonyms/meaning—appear in TRAIN only, with no
  DEVELOPMENT or HELD-OUT examples.
- Exact question strings and exact phase bodies are unique within each split.
  Source-document intersections across TRAIN, DEVELOPMENT and HELD-OUT are zero.
  These are useful structural properties, but they do not remove shared template
  wording or establish factual correctness.
- Average phase-body lengths are approximately 115 words for Intent Recognition,
  653 for Step-by-Step Reasoning, and 264 for Final Answer. Equal phase weighting
  prevents token count alone from dominating the training objective, but repeated
  long-form structures remain a template-learning risk.

These are baseline measurements for the existing archive, not an approval for training.
The earlier content audit recorded the same highly concentrated response patterns;
recalculate every metric after content revision. Keep the 32-record factual review
queue open until each item has been checked and documented.

## Appendix F2 generated-record compatibility

The loader accepts both the existing archived `phases` map and the canonical
Appendix F2 generated-record schema. Both normalize into the same native V2
document format and use the same tokenizer, phase-balanced objective, trainer,
checkpoint lineage and qualification gates; there is no second training pipeline.

Appendix F2 generated records contain:

- `id`, `dataset_version`, `template_version` (Operational Template v2.4),
  `task_type`, `stress_case`, `language_in`, `language_out`, `difficulty`,
  and `length_bucket`.
- `user_prompt` as the task context.
- `internal_reasoning` containing Phases 1–5 only, in order, with one trailing,
  non-empty `PHASE OUTPUT` line after each phase.
- `final_output` as answer text alone, with no Phase 6 heading or structural marker.
- `validation_review` as a non-empty `DATASET REVIEW ONLY` field.

The adapter validates the six-phase aliases, first-appearance order, phase-output
lines, loop-back labels, MENTRA/TEST ID prefixes, placeholders, basic numeric-literal
traceability and review-field separation. It removes `validation_review` entirely
before text serialization and training; it is not included in native document text
or model targets. The additional `source_document` field is required by the Mentra
provenance and source-disjoint split controls.

Loop-back repeats of Phases 3, 4 or 5 are preserved as separate chronological spans.
Their native `phase_id` remains the corresponding original phase ID, so the existing
phase-balanced loss groups all passes into the same phase mean. No seventh objective
or new model/checkpoint format is introduced.

Automated checks are not the entire readiness gate. F7 ID-block allocation, F4
batch-distribution review, F5 near-duplicate screening, factual/source checking and
the F6 human Accept/Reject process remain required. Numeric-literal tracing is a
basic screen, not proof of arithmetic correctness. Rejected or unreviewed records
must not enter the training archive. Keep SEALED TEST isolated as specified above.

## Loader, training and inference contract

- Preserve the approved one-based manifest phase IDs and serialized key/heading pairs:
  `intent_recognition` / `Intent Recognition`,
  `conceptual_analysis` / `Conceptual Analysis`, the matching Phase 3–5 keys,
  and `final_answer` / `Final Answer`. These are storage aliases for semantic
  Task Analysis, Knowledge Check and Final Output; do not rename them in isolation.
- Re-authoring phase bodies must be followed by regenerating shard hashes and rerunning
  phase completeness, source/template isolation, factual review, and the complete
  tokenizer/context audit. Never present a key/heading rename as content revision.
- The loader verifies exact shard inventory and hashes, one-based canonical phase
  order, frozen tokenizer identity, TRAIN/DEVELOPMENT/HELD-OUT counts, and full
  trajectory context length. The intended maximum is 8,192 tokens; no phase is
  silently truncated.
- The training objective reports each phase separately and gives the six phase-level
  means equal weight within each complete trajectory. TRAIN and DEVELOPMENT are
  used by training and model selection; HELD-OUT remains sealed until candidate and
  evaluation protocol are frozen.
- The public inference API requires EOS and six non-empty phase sections in exact
  serialized order, then returns only the Phase 6 body. Malformed or truncated
  trajectories fail closed. Public final-answer diagnostics use that final-only route; private, ledger-bound
  phase review uses separate captures; continuation telemetry suppresses free-form reasoning samples
  for reasoning-exposed checkpoints. This is an application/API boundary, not a
  cryptographic private channel.
- The Colab T4 notebook now clones the sole active branch, `main`, and requires a reviewed, hash-bound lesson plan. The shared training engine runs
  the 8,192-token T4 hardware preflight after plan validation and before training. Synthetic boundary tests and CPU feasibility
  checks are not substitutes for a real T4 run or evaluation with a trained reasoning
  checkpoint.


### Archive integrity correction

The two December 23 input ZIPs with SHA-256
`689be0fc3766f6092b000fa9d2475f69e87e2a60b30328b59de4a03a227c3941`
contain a stale digest for `manifest.json`. The corrected package
`mentra_reasoning_dataset_verified.zip` changes only that entry in
`sha256_manifest.json`. Its manifest digest is
`324c3dc9e94a6b728129a6cf854aae9fb938ff9873437878e258b05ae0cf866d`.
All 47 JSONL shards are unchanged. Verify the package with the standard loader.
This correction covers file integrity only. Factual review remains open.

## v2.9 production readiness and review workflow

The canonical DOCX revision is pinned by `mentra.evaluation.reasoning.SPEC_SHA256`.
The archive's 1,664 TRAIN and 320 DEVELOPMENT trajectories remain unchanged.
The 27 frozen seeds are TRAIN only; they and reviewed scaffold examples with v2.4
PHASE OUTPUT markers must be incorporated before the scaffold can run. Legacy
unmarked trajectories remain eligible for full reasoning after review. The
document/source grouping audit is not proof of problem-family isolation. A human
reviewer must resolve underlying problem families, factual correctness and
near-duplicates. Do not claim the current archive has passed those checks.

For each stage, prepare the following private JSON plan (schema
`mentra-reasoning-plan-v1`). Values are real receipts, never placeholders:

| Field | Required content |
|---|---|
| stage | scaffold, full, or targeted; in that order (targeted optional) |
| specification_version, template_version, specification_sha256, separator | v2.9, v2.4, SPEC_SHA256 and SEPARATOR constants |
| dataset_version, dataset_manifest_sha256, test_version, sealed_records_sha256 | frozen content and test versions; verified source manifest hash and native sealed source_digest |
| reviewed_by, review_audit_sha256 | named human review and hash of its factual, deduplication and family audit |
| factual_review_passed, duplicate_review_passed, family_review_passed | true only after the corresponding review actually passes |
| tokenizer_sha256, parent_checkpoint_sha256, parent_weights_sha256 | native frozen tokenizer and actual accepted parent |
| original_baseline_checkpoint_sha256 | pre-scaffold accepted checkpoint; preserve through all stages |
| training_ids, development_ids, train_sha256, development_sha256 | selected IDs and native source_digest of each exact selected split; distinct from prior replay/retention sources |
| problem_families | array of {id, split, family, sha256} for every visible reasoning record plus sealed hash-only inventory; same underlying family must stay in one split |
| budget | every BUDGET_FIELDS entry from actual LanguageOptions, including steps, evaluation interval, patience, min delta and runtime |
| baseline | reviewed DEVELOPMENT capture as described below |
| exit_thresholds | keys format and all six PHASE_KEYS, each a positive rate <=1; scaffold format must be 1 |

Keep the sealed inventory with the independent custodian. Only IDs, native hashes
and opaque family labels are included in the plan; no sealed prompts, answers
or failures. Review against all relevant prior reasoning sources, not just the
selected slice. Hash the frozen native plan with `mentra.tokenization.bpe.digest`.
The trainer checks the selected source digests, family inventory, baseline review,
stage predecessor, exact parent and preregistered budget before optimization.
Recovery uses the persisted plan and exact engine/protocol. The existing ledger
does not advance on loss alone.

Use `capture_review(parent_checkpoint, selected_development, private_output,
strict=stage == "scaffold", device="cuda:0")` from
`mentra.evaluation.reasoning` to obtain genuine native output for the baseline
(read-only; CPU is also supported). Set the same strict policy for the candidate.
Capture files are private, exclusive-create, and may contain model-generated
internal sections. Never upload them to Git or expose them through the public API.
For each captured item, a reviewer supplies id, boolean phases (all six native
keys), evidence (nonempty evidence for each phase), primary_failure (one failed
phase or null), and validation_claimed_pass (boolean). `review_capture` binds
those judgments to the capture and takes format, language and stress metadata
from the capture itself. It returns the reviewed score input; `summarize_review`
and `compare_reviews` compute the actual format, phase, category and severe-failure
rates. This is human assessment, not a claim that structural validation checks facts.

After training, capture the selected candidate on the same DEVELOPMENT scope.
Use the normal independent transfer and retention qualification JSON with
`plan_sha256 = digest(plan)` and include `reasoning_review = review_capture(...)`.
The ledger recomputes both the existing independent qualification and reasoning
exit criteria. A rejected stage cannot advance. A scaffold pass establishes format
only; report its competence scores separately. Full/targeted acceptance also
requires phase thresholds, non-regressed and improved (or already perfect) final
accuracy, and no severe validation-pass/wrong-answer case. Every regression is
reported, including language and stress-case groups.

After the full or targeted checkpoint is accepted and all training decisions
are frozen, the independent custodian may call `capture_final_comparison` with
the ledger, original baseline checkpoint, reviewed sealed native records,
a fresh persistent private output directory, and freeze receipt. The freeze
has reviewed_by, candidate_checkpoint_sha256, baseline_checkpoint_sha256,
plan_sha256, sealed_records_sha256, and test_version, all matching the accepted
plan. Review both captures and use compare_reviews. The report is final evidence
only; neither the sealed captures nor their review may select or accept weights.
If further improvement is needed, use independent TRAIN/DEVELOPMENT evidence
and a new untouched final test. Metacognition follows the validated reasoning stage.

The canonical notebook consumes an explicit reviewed plan and never publishes
data or reads sealed records in its training preparation cells. A real T4
preflight, reviewed scaffold and baseline, frozen family audit and exit criteria
are still required for production. This alignment performs no production training.

## DS03-v1 real-corpus smoke test (owner pilot)

Use the two original, private owner uploads `DS03-v1_merged_MENTRA-028-297.txt`
and `DS03-v1_registry.txt`. The smoke script pins both SHA-256 digests and the
frozen tokenizer. It audits all 270 examples, selects 24 TRAIN and 8 DEVELOPMENT
from disjoint source batches (20/4 and 6/2 English/Kiswahili respectively), and
does not open sealed data or write source files. The reviewed upload yielded
234 structurally valid examples (1,000–5,622 tokens) and 36 rejected examples.
This is an engineering sample, not a factual or problem-family audit, not an
accepted dataset, and not evidence of learned reasoning.

Run from the repository root in Colab with an NVIDIA T4 and PyTorch installed.
Upload the two files privately to `/content`, then run:

```bash
PYTHONPATH=src python tests/integration/reasoning_corpus_smoke.py \
  --pilot /content/DS03-v1_merged_MENTRA-028-297.txt \
  --registry /content/DS03-v1_registry.txt \
  --t4 --report /content/mentra-smoke-report.json
```

Omit `--t4` for the CPU-only format/tokenizer audit. The optional CUDA path
checks native windows, padding/EOS and six-phase supervision, strict final-only
rendering, the full 8,192-token synthetic hardware preflight, four disposable
real-row optimizer updates and before/after development loss by phase. It uses
random disposable weights, not the accepted parent, and writes no checkpoint
or ledger. It does not exercise production continuation, replay or recovery;
the existing shared trainer and production gates remain mandatory. Keep the
report private, and use a new report filename for each run.

### Pilot corrections for the dataset authors

- MENTRA-208–237: place the explicit loop-back directive before the trailing
  `PHASE OUTPUT` in the first-pass validation section; keep the answer and
  correction sequence intact.
- MENTRA-172, 195, 207, 272, 273: check unsupported final-answer numeric
  literals against the prompt and Phases 3/5; trace real quantities explicitly,
  distinguish list ordinals from quantities, and correct only factual errors.
- MENTRA-295: distinguish the internal checklist label from a phase heading
  (e.g. `Validation requirement:` rather than `Validation:`).
- Supply actual `source_document` batch provenance and an independent
  problem-family inventory for production, plus domain metadata where known.
  The smoke adapter derives batch provenance only from the pinned registry's
  exact ID ranges. Do not infer family independence from batch separation.

Keep the original pilot unchanged. Corrections belong in the author's dataset
workflow, and a changed file requires a new audited digest before this smoke
selection can be reused. The 43 larger batches may be converted separately;
there is no need to finish all of them before this engineering check.
