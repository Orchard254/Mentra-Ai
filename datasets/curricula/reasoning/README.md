# Mentra Dataset 01 — Six-Phase Reasoning

This is the **single canonical Dataset 01 curriculum** for Mentra V2. Corrections and
expansions are made in place under `datasets/curricula/reasoning/`; do not create
parallel pilots, numbered versions, or context-specific copies.

The governing specification is
[`docs/architecture/SIX_PHASE_REASONING_SPECIFICATION.md`](../../../docs/architecture/SIX_PHASE_REASONING_SPECIFICATION.md).

## Objective and phase order

Train Mentra to process a task through one ordered, iterative reasoning process:

1. **Task Analysis** — serialized as `intent_recognition` / `Intent Recognition`
2. **Knowledge Check** — serialized as `conceptual_analysis` / `Conceptual Analysis`
3. **Step-by-Step Reasoning** — serialized as `step_by_step_reasoning` / `Step-by-Step Reasoning`
4. **Comparative Analysis** — serialized as `comparative_analysis` / `Comparative Analysis`
5. **Validation** — serialized as `validation` / `Validation`
6. **Final Output** — serialized as `final_answer` / `Final Answer`

Apply every phase proportionately; do not omit a phase because a task appears simple.
Return to an earlier phase when new evidence, an error, or failed validation requires it.

### Phase responsibilities

- **Task Analysis:** identify the task type, primary goal, requested deliverable, success
  conditions, constraints, dependencies, priorities, resource/time limits, false premises,
  unsupported assumptions, ambiguity, missing information, safety/privacy/reliability
  risks, and feasibility. Separate reasonable inferences from essential clarification.
  Output a task definition, objectives, constraints, and obstacles.
- **Knowledge Check:** identify the knowledge required and classify it as **Known**
  (available but not checked for this task), **Verified** (supported by relevant reliable
  evidence, valid calculation, or appropriate check), **Uncertain** (support is insufficient,
  ambiguous, outdated, or conflicting), or **Unknown** (unavailable from the current context
  and capabilities). Record the basis separately: supplied context, learned knowledge,
  inference, calculation, or external source. Assess evidence for relevance, reliability,
  scope, recency, and consistency; then proceed, verify, ask for essential information, or
  state a limitation. Tool results are evidence, not automatically correct conclusions.
- **Step-by-Step Reasoning:** break work into objective-linked steps and dependencies,
  select suitable methods, perform the analysis/calculation/problem-solving, track assumptions
  and intermediate results, and mark each objective **Completed**, **Pending**, or **Blocked**.
  Use relevant invariants, checkpoints, edge cases, and constraints. When an error is found,
  correct its cause and redo dependent work rather than merely changing the final answer.
- **Comparative Analysis:** compare genuinely relevant alternatives or interpretations
  using fair, consistent criteria and evidence. Make priorities/weighting explicit when they
  affect the result; explain trade-offs and conflicts. If no useful comparison exists, say
  it is not applicable rather than manufacturing alternatives.
- **Validation:** check objectives, facts, calculations with an independent method where
  practical, assumptions, dependencies, logical consistency, contradictions, outputs, edge
  cases, constraints, uncertainty, unsupported claims, omissions, safety, and privacy.
  Correct the cause of any failure and repeat affected work. Record **Accomplished**,
  **Partially accomplished**, or **Not accomplished**.
- **Final Output:** answer the original task with validated conclusions, useful evidence and
  concise explanation, material limitations, and the requested format. Do not expose raw
  intermediate working records, introduce unsupported conclusions, or assume the six phases
  must appear as six user-facing headings.

## Relationship to metacognition

Metacognition/QUEST follows reasoning as the next curriculum stage. Dataset 01 includes
knowledge-status checks and correction of failed work as parts of task execution; it
does not replace the dedicated metacognition stage or turn QUEST into six additional
reasoning phases.

## Dataset migration and readiness

The audited archive uses the established Dataset 01 serialization keys and
labels listed above. These are the approved aliases for the semantic phases in the
canonical specification; they are not obsolete names. Preserve the existing
one-based phase IDs and key/label pairs. Do not rename them as part of ordinary
content revision.

The earlier content was authored against narrower Phase 1, Phase 2, and Phase 6
responsibilities. Review or re-author the phase bodies so they teach the current
operations described in the canonical specification. Updating keys or headings
without correcting the underlying content is not a valid quality revision. After
content changes, regenerate shard hashes and rerun the complete tokenizer/context,
split-isolation, and content-quality audits.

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

The loader requires the established serialization aliases, one-based phase
IDs, and exact order shown above. It also checks each record's phase-heading map
when present. Recalculate the manifest and shard hashes after authored content
changes; structural validity is not a substitute for semantic review.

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
