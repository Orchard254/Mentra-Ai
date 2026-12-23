# Maintained system architecture

**Mentra is one project-owned neural student, taught through one ordered curriculum, using one training engine and one accepted checkpoint lineage.** The 16 subsystem domains are responsibility boundaries around this student; they are not separate students, grade models, or competing workflows.

The machine-readable source of truth is the subsystem registry in architecture/modules.json. The repository currently has **12 active domains and 4 reserved domains**. Reserved domains are not implemented pipelines and must not be used to justify duplicate capabilities elsewhere.

## Locked student configuration

| Component | Canonical setting |
|---|---|
| Model | Native decoder-only Transformer |
| Parameters | 4,458,752 |
| Layers / width / heads | 4 / 256 / 4 |
| Feed-forward width | 768 |
| Tokenizer | Frozen mentra-byte-bpe-v2, vocabulary 4,096 |
| Production context | 8,192 tokens |
| Output head | Tied to token embeddings |

The foundation profile is the same parameterization at a 512-token context and is retained only as the accepted lineage's pre-extension state. The single approved transition extends RoPE context to the student profile without changing parameter shapes or initial weight values. Once extended, lessons continue with the student profile. Do not create a parallel reasoning model or switch back and forth between profiles.

## One curriculum

The maintained document stage order is defined once in src/mentra/data/documents.py:

1. letters
2. sentences
3. stories
4. paragraphs
5. reasoning
6. metacognition

The reasoning stage follows the canonical [six-phase reasoning specification](SIX_PHASE_REASONING_SPECIFICATION.md): task analysis, knowledge check, step-by-step reasoning, comparative analysis, validation and final output. The metacognition/QUEST stage follows reasoning. The 40 subject domains are content coverage inside the reasoning curriculum, not independent lesson engines or model copies.

## One data-to-student path

Authorized lesson sources enter data.documents and data.reasoning. The resulting native documents are encoded with the frozen byte-BPE and passed to the one modeling.language student. All training calls use training.language. The training.continuation layer prepares the next lesson and 15% replay, while evaluation.language measures development and prior-skill retention. The curriculum planner records the candidate decision in the one accepted ledger. Artifacts and inference load the same checkpoint lineage; interfaces expose one public mentra v2 command surface.

## One training lifecycle

- **Start a new lesson:** mentra v2 continue reads the accepted checkpoint, validates prerequisites and sources, resets the optimizer at the lesson boundary as defined by the continuation contract, and calls the shared trainer. Previous lessons are replayed at the fixed 15% quota.
- **Recover an interruption:** mentra v2 recover restores the exact same run, optimizer state, sampler/RNG state, tokenizer, sources and protocol from its last immutable checkpoint. Recovery is not an alternate model or a second lesson path.
- **Review a candidate:** the shared evaluation/ledger process checks new-skill development improvement and previous-skill retention. Independent, hash-bound transfer and retention qualification is required before a child can be accepted.
- **Reject a candidate:** its artifacts and rejection reason remain recorded; the accepted pointer remains on the previous accepted checkpoint. This is the one lineage protecting the student, not a fallback student.

## One objective implementation

All lesson data is adapted to the same native document schema and passed through training.language.

- Ordinary lesson targets use causal next-token cross-entropy.
- Six-phase reasoning trajectories carry byte-accurate phase spans. The shared loss calculates a mean for each phase and equally weights the six phase means within each trajectory.
- Earlier lesson replay rows remain in the same batch and use their standard document loss.
- Complete reasoning trajectories are not truncated. The canonical reasoning context is 8,192 tokens.
- The tokenizer is frozen; new approved TRAIN sources must round-trip byte-for-byte through it.

Lesson-specific behavior is configuration and metadata within the shared engine. It is not permission to create a separate trainer, tokenizer, checkpoint schema or curriculum.

## Core ownership

| Domain | Canonical responsibility |
|---|---|
| data | rights, source provenance, split isolation, native document schema and reasoning adapter |
| tokenization | frozen byte-BPE and exact byte offsets |
| modeling | one neural architecture and parameterization |
| training | shared objective, optimizer, recovery and continuation |
| evaluation | development loss, transfer probes, prior-skill retention and sealed diagnostics |
| curriculum | lesson order and accepted-checkpoint ledger |
| artifacts | strict safe checkpoint serialization and integrity |
| inference | native student generation |
| interfaces | single public CLI |
| orchestration | bounded teacher/student/evaluator coordination |

See module ownership, the learning contract, and the agent rules for detailed boundaries.


## Autonomous learning control

The shared trainer records training and DEVELOPMENT loss, phase-level and sampled
 domain-level diagnostics, persists bounded controller state across recovery, and
selects the best trained DEVELOPMENT checkpoint separately from the latest recovery
checkpoint. See [Autonomous Learning Control](AUTONOMOUS_LEARNING_CONTROL.md) for
its bounded actions and qualification boundaries.
