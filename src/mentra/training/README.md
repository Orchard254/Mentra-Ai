# Training subsystem

**Status:** active. This is the single training engine for the one maintained V2 student.

## Canonical implementation

- **language.py** owns the shared next-token training loop, optimizer, batching, checkpoint cadence, exact recovery, and reproducible source/protocol receipts.
- **objectives.py** owns the ordinary and six-phase-balanced loss functions used by that shared loop.
- **continuation.py** is the curriculum boundary around that same engine. It loads the accepted parent, applies the lesson policy, replays 15% of prior TRAIN exposure, measures prior DEVELOPMENT retention, and records the candidate decision in the same ledger.
- **runtime.py** owns shared device, attention, autocast, optimizer-restore and T4 preflight behavior.
- **data/reasoning.py** adapts six-phase reasoning examples into the standard native document schema. It does not own a trainer or checkpoint format.

There is no separate reasoning trainer, reasoning checkpoint schema, or alternate student.

## One training lifecycle

1. **New lesson:** mentra v2 continue loads the current accepted student and calls the shared training engine through continue_lesson.
2. **Interrupted lesson:** mentra v2 recover resumes the exact immutable checkpoint, optimizer, sampler/RNG state, data, tokenizer and protocol from that same run. Recovery does not start a new student or lesson.
3. **Candidate review:** mentra v2 review-candidate evaluates the completed candidate against the accepted parent. It can move the accepted pointer only when the development/retention policy and independently hash-bound transfer/retention qualification pass.

A rejected candidate remains an immutable record. The accepted pointer continues to identify the last accepted checkpoint. This is lineage protection, not a second workflow or a backup student.

## Lesson objectives inside the shared trainer

All lessons use the native V2 document and tokenizer pipeline with supervised next-token prediction.

- Ordinary lesson documents use token-level causal cross-entropy.
- Reasoning documents carry six UTF-8 byte spans. For each complete trajectory, the mean cross-entropy of each of the six phases is calculated separately and the six phase means receive equal weight.
- Reasoning replay documents from earlier stages remain ordinary rows in the same batch and are trained by the ordinary document objective. No trajectory is truncated.
- Metacognition is the next curriculum stage after reasoning; it uses the same student, tokenizer, trainer and checkpoint lineage.

These are objective settings over one trainer, not independent pipelines.

## Locked production contract

- Model: LanguageConfig.student() — 4 layers, width 256, 4 heads, FFN 768, vocabulary 4,096, context 8,192, **4,458,752 parameters**.
- Tokenizer: frozen mentra-byte-bpe-v2, 4,096-token vocabulary.
- New-source reuse: the tokenizer is not refitted. New TRAIN text must round-trip exactly through the frozen tokenizer.
- Prior-lesson rehearsal: 15% of training exposure.
- New lesson: preserve the accepted parent's weight identity and append one child decision to the existing ledger.
- Qualification: the held-out sealed set is not used for training, tuning, selection or automatic acceptance.

## Engineering requirements

Do not add a second trainer, duplicate checkpoint schema, replacement root, alternate model profile, or task-specific training loop. Extend the shared engine through explicit, tested options when a genuinely different lesson objective is required.

Tests: tests/unit/test_language_training.py, tests/unit/test_continuation.py, tests/unit/test_training_phase_balanced.py, plus the end-to-end CLI smoke under tests/integration/.
