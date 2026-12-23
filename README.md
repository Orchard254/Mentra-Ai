# Mentra AI

Mentra is one project-owned neural student progressively taught through a verified curriculum. It is not a wrapper around another model. The project has one maintained V2 student, one tokenizer, one shared training engine, one curriculum and one accepted checkpoint lineage.

**Development:** `main` is the sole active branch. Start from its latest remote
revision and follow [AGENTS.md](AGENTS.md) for verified, non-force integration.

## Permanent architecture

| Component | Maintained production choice |
|---|---|
| Student | Native decoder-only Transformer |
| Parameters | 4,458,752 |
| Layers / width / heads / FFN | 4 / 256 / 4 / 768 |
| Vocabulary | Frozen byte-BPE, 4,096 tokens |
| Context | 8,192 tokens |
| Training engine | src/mentra/training/language.py |
| New lesson continuation | src/mentra/training/continuation.py |
| Acceptance | src/mentra/curriculum/planner.py |

The 512-token foundation profile is the existing lineage's pre-extension context state. The maintained student profile extends the RoPE context to 8,192 without changing parameter shapes or initial weights. Do not create a 12.19M/300M replacement model, second student, second trainer or fallback lineage.

## One curriculum

The maintained stage order is:

1. letters
2. sentences
3. stories
4. paragraphs
5. reasoning
6. metacognition

The reasoning stage teaches six connected phases: Task Analysis, Knowledge Check, Step-by-Step Reasoning, Comparative Analysis, Validation and Final Output. Dataset 01 retains historical storage/serialization labels for Phases 1, 2 and 6: `intent_recognition` / `Intent Recognition` map to Task Analysis; `conceptual_analysis` / `Conceptual Analysis` map to Knowledge Check; and `final_answer` / `Final Answer` map to Final Output. These labels preserve the existing audited training serialization and do not redefine the canonical phases. See `docs/architecture/SIX_PHASE_REASONING_SPECIFICATION.md` for the mapping. The QUEST/metacognition curriculum follows reasoning. The 40 subject domains are content coverage within reasoning, not independent pipelines.

## One training path

All lessons use the same native document schema, frozen tokenizer, Transformer, shared trainer and ledger.

- Ordinary lesson data uses supervised causal next-token cross-entropy.
- Reasoning records use byte-accurate phase spans; the six phase-level mean losses receive equal weight within each complete trajectory.
- Earlier accepted skills receive the fixed 15% replay exposure during a new lesson.
- Reasoning trajectories are never truncated and use the full 8,192-token context.
- New lesson data must be approved and round-trip exactly through the frozen tokenizer.
- DEVELOPMENT and independent transfer/retention evidence determine acceptance. SEALED records never train or tune the student.

There are two engine operations, not two workflows: continue begins a new lesson from the accepted student; recover resumes the exact interrupted run. After training, review-candidate can accept a child only when all checks pass. Rejection leaves the same accepted parent active; it does not create a replacement student.

## Setup

Python 3.10+ and PyTorch are required.

- Install: python -m pip install -e ".[dev]"
- Hardware/software feasibility: mentra v2 probe
- Tests: pytest -q tests
- Package build: python -m build --no-isolation

The probe is a disposable feasibility check. It does not initialize or promote a production student.

## Canonical curriculum operations

Inspect the exact command contract with mentra v2 continue --help, mentra v2 recover --help, mentra v2 review-candidate --help, mentra v2 evaluate --help and mentra v2 export-lineage --help.

- continue requires the existing accepted ledger, approved lesson corpus and frozen tokenizer. It calls the shared training engine and records a candidate against the current parent.
- recover uses the exact saved checkpoint and original run protocol. It cannot change the dataset, tokenizer, model or optimizer configuration.
- review-candidate requires the candidate, current accepted ledger and independently reviewed, hash-bound qualification. Only this acceptance operation can move the accepted pointer.
- evaluate reports stage-appropriate DEVELOPMENT metrics and samples. Sealed diagnostics are separate and are not a training or tuning signal.

From-scratch production initialization is disabled. The train --smoke path is for disposable engineering verification only.

## Data handling

Every lesson document carries provenance, authorization, content hashes, stage, split and source/template-family identity. Keep TRAIN, DEVELOPMENT and SEALED data separate. Keep sealed examination content outside the public repository and all training corpora. Preserve the frozen tokenizer and all existing source receipts when adding lessons.

For Dataset 01, authoring workbooks are review material. The consolidated native JSONL documents are the actual training inputs. Review accuracy, duplicate/template concentration, source leakage and the 8,192-token maximum before training.

## Project structure

- src/mentra/data/: native document validation and lesson adapters.
- src/mentra/tokenization/: frozen byte-BPE.
- src/mentra/modeling/: the single Transformer.
- src/mentra/training/: the shared trainer and lesson continuation.
- src/mentra/evaluation/: development, transfer, retention and sealed diagnostics.
- src/mentra/curriculum/: one progression/acceptance ledger.
- src/mentra/artifacts/: strict checkpoint serialization and integrity.
- src/mentra/inference/: standalone student generation.
- src/mentra/interfaces/: the single public mentra v2 CLI.
- research/: historical evidence, including negative results; it is not an alternate production path.

See the [LEARNING_CONTRACT.md](docs/product/LEARNING_CONTRACT.md), architecture overview, module boundaries and agent rules.

## Historical boundary

V1 and its earlier qualification program are archived. Their records and tests remain available as historical evidence but are not active training workflows. Do not restart them or use them as an alternative to the maintained V2 student.
