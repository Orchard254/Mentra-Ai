# Mentra subsystem contracts and agent-proof layout

**Mission authority:** [Mentra Academy](../product/LEARNING_CONTRACT.md). All 16 responsibilities serve ONE native student that is progressively taught using lesson datasets and assessed for earlier-skill retention. These domains are not alternative school years or independently trained student copies. A README-only reserved mechanism cannot be called working.

The **machine-readable source of truth** is [`architecture/modules.json`](../../architecture/modules.json). **Exactly 16 stable subsystem boundaries** are reserved by architecture; this is not a claim that all 16 are implemented. Twelve have working initial code, four remain reserved for the approved research/product roadmap.

## Design principles

- Organize **by responsibility**, never by current milestone, date, worker, ticket, model version or experiment number.
- A domain owns its code, public entry points, tests and contract. Add functionality to the domain's existing canonical file until a coherent new file is justified by a task and tests. **Source files must stay below 400 physical lines**; file splits must follow real responsibilities rather than task numbers.
- A new domain requires a reviewed ADR and a manifest update. **No new top-level Python module** under `src/mentra` except the small stable CLI entry point and package bootstrapping.
- Names must describe a stable responsibility: `corpus.py`, `trainer.py`, `metrics.py`, `checkpoints.py`. Forbidden: `trainer_v5.py`, `new_model.py`, `final_fix2.py`, `task39.py`.
- Reserved domains contain a README describing their ownership. **They intentionally have no runnable Python** until they deliver independently tested behavior. Python source control cannot preserve an empty directory.
- The production public CLI stays `mentra` and `python -m mentra`; implementation is `mentra.interfaces.cli`, allowing internal module moves without breaking user commands.
- Keep immutable history at archive SHA `606169f40461ac0fc3e27b7f38beade5edcd1df1`. Move archived experimental code into the new tree only when its value is independently demonstrated.

## Boundaries and verification status

| Mechanism | Canonical folder | Now | Evidence required to graduate |
|---|---|---|---|
| Data and provenance | `data` | Implemented (basic corpus) | per-lesson rights, prerequisite labels and independent train/diagnostic/val/sealed splits; F2 identity-copying lesson generator `copying.py` (preregistered, capacity-audited; not yet trained) |
| Tokenization | `tokenization` | Implemented (UTF-8 byte) | byte round trip, vocabulary invariance, tokenizer migration checks |
| Neural model | `modeling` | Implemented (original Transformer) | forward/causal mask, gradients, checkpoint compatibility |
| Training | `training` | Implemented (scratch, exact **same-data** resume, new-lesson continuation and verified teacher-directed micro-updates) | independently measured old-skill retention and promotion after a real lesson |
| Evaluation | `evaluation` | Implemented (byte metrics only) | K0 letter/case/ordering unseen exams; K1 new skill, all-prior retention, independent reasoning suites |
| Curriculum | `curriculum` | Implemented (V2 development acceptance ledger only) | prerequisite graph, per-subject lesson planning, diagnosis/remediation and competency-based promotion |
| Teachers | `teachers` | Implemented (provider-neutral decision engine; two deterministic local policies, wired into the native lesson runner) | independently verified new lesson catalogs and real retention evidence after training; external paid provider adapters require owner approval; V2 TRAIN answer-key adapter is not a mastery evaluator |
| Concepts | `concepts` | Reserved | novel-combination transfer independent of memorization |
| Continual memory | `memory` | Experimental implementation | frozen-base adaptive residual sidecar; compare retention/adaptation against shared fine-tuning and replay before any product integration |
| Checkpoints/artifacts | `artifacts` | Implemented | parent/child accepted-checkpoint lineage, failed lesson rollback, source/data hash integrity, verified restore |
| Inference | `inference` | Implemented | no external teacher, reproducible standalone generation |
| Interfaces | `interfaces` | Implemented (CLI with config-driven `v2 adaptive-lesson`, local V2 student, grading and sealed transfer/retention assessor adapters) | HTTP API only after security and model readiness |
| Orchestration | `orchestration` | Implemented (bounded coordinator, progress-gated progression and answer-free hash-chained session records) | durable jobs and persisted session recovery after a real lesson; failure visibility |
| Observability | `observability` | Reserved | usage, compute, trace and cost metrics independent of provider |
| Governance | `governance` | Reserved | license, privacy, evaluation and budget safety gates |
| Infrastructure | `infrastructure` | Implemented (doctor) | CPU/GPU environment diagnostics without hidden spending |

## Import direction

`interfaces` and `orchestration` may coordinate dependencies, but lower-layer domains must not import the public CLI, hosted services or orchestration; `modeling` and `tokenization` must remain self-contained. Teachers are optional and **never** a dependency of model inference. The package layout and critical boundaries have executable architecture tests.

## Test policy

Every implemented domain has a focused file at `tests/unit/test_<domain>.py`. Integration tests live under `tests/integration/`, architecture/contract tests under `tests/architecture/`, with safety tests in `tests/safety/` as that suite grows. Activation of a reserved mechanism requires replacing its README-only state with a real Python module, domain-specific unit tests, integration behavior and a manifest status change. This is a **gate**, not a collection of no-op stubs.

### Standard agent commands

```bash
python -m pip install -e '.[dev]'
mentra doctor
pytest -q tests/unit
pytest -q tests/architecture
pytest -q tests/integration
pytest -q
python -m build --no-isolation
```

For model behavior, additionally run relevant real train/generate/resume and isolated test data; do not treat directory structure as scientific progress.
