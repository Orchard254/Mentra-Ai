# ADR 0008: One canonical Mentra student and learning pipeline

- **Status:** Accepted as the long-term architecture for active development
- **Date:** 2026-12-22
- **Supersedes:** Any active interpretation that treats the archived V1 CLI, the V2 Academy continuation engine, or the Dataset 01 reasoning trainer as separate candidate students.

## Context

The repository accumulated separate entry points as work evolved:

1. The original V1 stack (MentraLM, byte tokenizer, legacy artifact format) remained exposed through the public CLI after V2 became the only active track.
2. V2 introduced the maintained native Transformer, frozen byte-BPE tokenizer, native checkpoint format, continuation engine and acceptance ledger.
3. Dataset 01 was subsequently given its own long-context model profile, trainer, checkpoint schema and evaluation entry point. That trainer initializes fresh weights and does not continue the accepted V2 checkpoint.

The result is multiple paths that look like competing learners. This contradicts the product contract: one project-owned student is taught incrementally, examined for new capability and prior-skill retention, and continues from its accepted weights.

## Decision

Mentra has **one active student, one lineage, one tokenizer, one checkpoint schema, one trainer, one evaluator/acceptance authority and one curriculum progression**.

### 1. The student

The active student is the existing accepted native V2 learner. Preserve its accepted weights and historical checkpoint records.

The canonical long-context model shape is:

- Decoder-only Transformer with RoPE, RMSNorm, SwiGLU and tied input/output embeddings.
- Vocabulary: 4,096 IDs, using the frozen mentra-byte-bpe-v2 tokenizer.
- Four layers, model width 256, four attention heads and feed-forward width 768.
- Context window: 8,192 tokens.
- Parameter count remains the existing approximately 4.46 million.

The context expansion uses RoPE and does not change parameter tensor shapes. It is a compatibility-preserving extension of the accepted student, not a new model, reset or parallel candidate. The implementation must verify exact parameter-name/shape compatibility and the pre/post migration weight digest before it can write the extended-context checkpoint. The current accepted checkpoint is not to be overwritten.

The 12.19M profile and the 300M proposal are not active baselines. No larger model is to be started merely because it is available as another option.

### 2. One training engine

The canonical implementation is the native V2 engine:

- src/mentra/training/language.py — the sole optimizer/training implementation.
- src/mentra/training/continuation.py — continues from the last accepted checkpoint, includes declared replay, measures prior-skill retention and asks the curriculum authority to adjudicate.
- src/mentra/artifacts/language.py — sole active checkpoint schema (mentra-native-v2).
- src/mentra/curriculum/planner.py — sole active lineage and acceptance ledger.
- src/mentra/tokenization/bpe.py — sole frozen tokenizer implementation.
- src/mentra/modeling/language.py — sole active student architecture.

Dataset-specific code may prepare lesson records, calculate loss masks or generate evaluation items. It must not instantiate a second student, initialize new weights for a later lesson, define a competing checkpoint schema, or create another acceptance ledger.

### 3. Dataset 01 is a lesson in the same lineage

The six-phase reasoning curriculum remains the first reasoning dataset and QUEST/metacognition remains the subsequent stage. They are not separate models or training engines.

Dataset 01 must be adapted into the native V2 document/provenance schema. Its six phase boundaries must be preserved as supervision metadata. Complete trajectories must remain intact; the 8,192-token context is required for the audited maximum trajectory.

The sole V2 trainer must support two loss modes in the same checkpoint/optimizer/continuation system:

- Ordinary lesson documents: native next-token cross-entropy with the declared answer/context mask.
- Six-phase reasoning trajectories: compute token cross-entropy separately for each of the six phase regions, take the mean within each phase, then average the six phase losses per trajectory. This gives phases equal contribution rather than allowing the longest phase to dominate by token count.

Replay, optimizer accounting, resume, candidate checkpoint saving, retention evaluation and acceptance remain those of the canonical engine. The former mentra-reasoning-training-v1 trainer/checkpoint path is not a second supported training route; its data serialization and phase-loss logic must be reused or migrated into the canonical V2 engine, then its independent training entry point retired.

### 4. One evaluation and acceptance standard

Every lesson preregisters:
- the capability being taught and its prerequisites;
- training and development sources;
- independent transfer/mastery probes kept out of training and model selection;
- prior accepted-skill retention probes;
- explicit pass thresholds and source/hash identities.

Development loss is a training diagnostic, not proof of mastery. A candidate cannot be accepted solely because its loss fell. The acceptance decision must include independently scored new-skill evidence and prior-skill retention. Sealed confirmation data is opened only after the candidate and protocol are frozen; it cannot be used to tune the candidate.

A failed lesson does not create a new student or a backup student. The accepted parent remains the current student. Remediation is a bounded next lesson on that same parent, with the failure recorded. This is normal progression control, not a parallel workflow.

### 5. One public interface

The public CLI exposes the maintained V2 command surface only. V1 implementation files and evidence remain archived for historical reproducibility, but V1 model/training commands are not exposed as active product workflows.

The smoke profile is only a disposable software test fixture. It is never an alternate learner, curriculum stage, accepted lineage or model fallback.

### 6. Data and curriculum sequence

The active curriculum remains a single dependency graph. Dataset 01 teaches the six-phase observable reasoning pattern; Dataset 02 teaches QUEST/metacognitive behaviours after reasoning. Subsequent subjects and lessons must be entered into that same curriculum and continue from the same accepted weights.

DOCX workbooks are authoring/review sources. The canonical JSONL/document records consumed by the trainer are the training data. Their conversion, rights, provenance, source-family isolation, phase annotations, hashes, and sealed split boundaries must be validated before teaching.

## Consequences

- No routine creation of model versions, backup workflows, parallel checkpoint lineages or alternative trainer implementations.
- Architecture changes are made only when required by a stated curriculum capability and must preserve the active student lineage where tensor compatibility permits.
- The accepted 4.46M student is retained; 8,192 context is achieved without multiplying parameters.
- Dataset 01 and Dataset 02 become curriculum stages of the same student.
- The codebase may retain historical V1 and research artifacts, but only the canonical V2 engine may create active student checkpoints.

## Required implementation gates

This ADR records the settled architecture. It does not claim that every migration is already implemented. The following items must pass before the canonical long-context reasoning lesson is run:

1. Add the 8,192-token long-context profile with exact state-dict compatibility against the accepted 4.46M profile.
2. Add an explicit, hash-verified in-lineage context-extension checkpoint migration; preserve the old accepted checkpoint.
3. Adapt Dataset 01 into V2 document records with byte-exact phase-span metadata and no complete-trajectory truncation.
4. Add phase-balanced loss to training.language.train, including batch sampling, checkpoint recovery and declared replay.
5. Add T4 full-context FP16/efficient-attention preflight and runtime support to the canonical trainer.
6. Require new-skill qualification and prior-skill retention in every acceptance decision.
7. Remove or retire the independent reasoning trainer and its checkpoint schema after all tests and notebook references are migrated.
8. Run CI (including unit, integration, CLI, Windows checkpoint-I/O tests and lint), then verify a single end-to-end continuation from the existing accepted checkpoint.

No new root lineage is permitted as a workaround for these gates.