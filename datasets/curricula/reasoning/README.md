# Mentra Dataset 01 — Six-Phase Reasoning

This is the **single canonical Dataset 01 curriculum** for Mentra V2. Corrections and
expansions are made in place under `datasets/curricula/reasoning/`; do not create
parallel pilots, numbered versions, or context-specific copies.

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
  trajectories fail closed. Development and sealed evaluations use the same
  final-only route; continuation telemetry suppresses free-form reasoning samples
  for reasoning-exposed checkpoints. This is an application/API boundary, not a
  cryptographic private channel.
- The Colab T4 notebook now clones the maintained feature branch and runs a standalone
  8,192-token preflight before loading data or training. The training engine repeats
  the hardware check at training time. Synthetic boundary tests and CPU feasibility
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
