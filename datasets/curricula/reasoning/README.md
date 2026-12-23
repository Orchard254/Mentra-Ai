# Mentra Dataset 01 — Six-Phase Reasoning

This is the **single canonical Dataset 01 curriculum** for Mentra V2. Corrections and
expansions are made in place under `datasets/curricula/reasoning/`; do not create
parallel pilots, numbered versions, or context-specific copies.

The governing specification is
[`docs/architecture/SIX_PHASE_REASONING_SPECIFICATION.md`](../../../docs/architecture/SIX_PHASE_REASONING_SPECIFICATION.md).

## Objective and phase order

Train Mentra to process a task through one ordered, iterative reasoning process:

1. **Task Analysis** (`task_analysis`)
2. **Knowledge Check** (`knowledge_check`)
3. **Step-by-Step Reasoning** (`step_by_step_reasoning`)
4. **Comparative Analysis** (`comparative_analysis`)
5. **Validation** (`validation`)
6. **Final Output** (`final_output`)

Apply every phase proportionately; do not omit a phase because a task appears simple.
Return to an earlier phase when new evidence, an error, or failed validation requires it.

### Phase responsibilities

- **Task Analysis:** identify the task type, goal, objectives, constraints, dependencies,
  conflicting requirements, false premises, missing information, assumptions, risks,
  and feasibility. Output a clear task definition and potential obstacles.
- **Knowledge Check:** identify the knowledge needed and classify it as **Known**
  (available but not independently verified for this task), **Verified** (supported by
  reliable evidence or valid calculation), **Uncertain** (confidence is insufficient),
  or **Unknown** (not available). Decide whether to proceed, verify, ask for essential
  information, or state a limitation. Tool results are evidence to assess, not
  automatically correct conclusions.
- **Step-by-Step Reasoning:** break work into objective-linked steps, select methods,
  perform the work, track intermediate results, and mark every objective
  **Completed**, **Pending**, or **Blocked**. Repair failed approaches and continue
  until each objective is addressed or its limitation is established.
- **Comparative Analysis:** compare relevant alternatives or interpretations using
  appropriate criteria and evidence. When comparison adds no meaningful value, state
  why it is not applicable; do not invent alternatives.
- **Validation:** check every objective, facts, calculations, assumptions, logic,
  outputs, constraints, uncertainty, unsupported claims, omissions, safety and privacy.
  Record the overall result as **Accomplished**, **Partially accomplished**, or
  **Not accomplished**. Return to the relevant phase and validate again when needed.
- **Final Output:** answer the original task using validated conclusions, necessary
  evidence and limitations, in the requested format. Do not expose intermediate
  working notes or introduce unsupported conclusions.

## Relationship to metacognition

Metacognition/QUEST follows reasoning as the next curriculum stage. Dataset 01 includes
knowledge-status checks and correction of failed work as parts of task execution; it
does not replace the dedicated metacognition stage or turn QUEST into six additional
reasoning phases.

## Dataset migration and readiness

The previously audited archive used the earlier labels and keys
(`intent_recognition`, `conceptual_analysis`, and `final_answer`). Those records
must not be made compliant by renaming keys alone: the Phase 1 and Phase 2
responsibilities have changed materially. Review or re-author phase content against
the current specification, then regenerate the manifest phase order, shard hashes,
and complete tokenizer/context audit.

The earlier inventory below is retained only as a **historical audit snapshot**, not
as proof that the archive has passed the current specification:

- Previous TRAIN inventory: 1,664 trajectories.
- Previous DEVELOPMENT inventory: 320 trajectories.
- Previous HELD-OUT TEST inventory: 400 source-document-held-out trajectories.
- Previous quarantine inventory: 18 incomplete records missing Phase 6.
- Previous factual/content review queue: 32 TRAIN-only records.

The former splits used 21 TRAIN source documents, 4 DEVELOPMENT source documents,
and 5 HELD-OUT TEST source documents. Reconfirm source-document isolation after any
content revision. Recalculate counts and all quality findings from the revised archive.

## Source archive manifest contract

The raw Dataset 01 archive consumed by `load_reasoning_corpus()` must retain
these manifest paths and identities:

- `tokenizer.sha256`: the frozen tokenizer digest above.
- `phase_order`: exactly six ordered objects with one-based `id` values 1–6,
  and the exact canonical `key` and `label` strings listed above.
- `model_context.recommended_window`: 8192.
- `model_context.measured_statistics.maximum_tokens`: measured over every
  complete TRAIN, DEVELOPMENT and HELD-OUT trajectory, no more than 8192.
- `model_context.measured_statistics.over_8192`: exactly 0.
- `splits.record_counts`: exact TRAIN, DEVELOPMENT and HELD-OUT record counts.
- `files` and `sha256_manifest.json`: exact shard inventory and SHA-256 values.

The loader rejects legacy phase names even when the record count and old token
length audit are otherwise valid. Recalculate the manifest and shard hashes only
after all phase content has been reviewed and re-authored.

## Long-context requirement

The intended reasoning context is **8,192 tokens**. The old serialization was audited
with the frozen Mentra BPE tokenizer, but its measured results do not certify the
revised phase labels or content. Re-run the full-corpus audit after the content update;
require every complete trajectory to fit within 8,192 tokens, including boundaries.
Never silently truncate a phase.

Tokenizer: frozen `mentra-byte-bpe-v2`, vocabulary 4,096,
SHA-256 `f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad`.
Do not refit or replace it. Store no token IDs or fixed-length windows; tokenize
complete trajectories at runtime.

RoPE's ability to represent dynamic positions does not prove that the 8,192-token
training path is memory-safe or efficient. The model configuration, trainer, attention
backend and Colab T4 execution path must support the full context before the canonical
training run.

## Training and inference contract

Use teacher-forced supervised next-token learning. The question is context; the six
ordered phase outputs are supervised targets. Replay complete trajectories across
passes; randomize trajectory order but never reorder phases within a trajectory.
Normalize the objective by phase so the longer Step-by-Step Reasoning phase does not
swamp the other phases. Report each phase's development loss separately.

This is supervised learning with repeated exposure, not reinforcement learning.
Dataset structure and loss reduction do not establish reasoning mastery; use
independent unfamiliar questions and the sealed test split for evaluation.

**Important boundary:** supervising Phases 1–5 as ordinary next-token text can teach
the model to emit them visibly. Calling them internal in dataset labels is not a
privacy mechanism. The training representation, generation interface and response
renderer must enforce that internal processing is consumed by the system and only
Phase 6 is shown to the user. This remains an implementation requirement until
runtime behavior has been tested.

## Quality and diversity requirements

Structural checks, hashes, phase completeness, unique IDs and split isolation are
necessary but do not prove factual correctness or reasoning quality. Factual review
must be completed; professional-domain educational material must not be presented as
verified professional advice without appropriate evidence and review.

The prior archive audit found highly concentrated question phrasing: "correct the
misconception that" appeared in 1,580/1,664 TRAIN questions, 320/320 DEVELOPMENT
questions and 320/400 HELD-OUT questions. It also found repeated phase-body wording.
These are historical findings that must be recalculated after revision.

Expand the canonical corpus in place with materially varied task forms, such as solve,
infer, explain, interpret evidence, choose and justify a method, debug an argument,
plan an investigation, compare cases and construct a proof. Keep source documents,
questions and solution structures distinct across splits. Include independently
authored transfer prompts whose templates are absent from TRAIN and DEVELOPMENT.
Do not make every question follow one misconception template.
