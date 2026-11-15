# Mentra subsystem contracts and agent-proof layout

**Mission authority:** [Mentra Academy](../product/LEARNING_CONTRACT.md). All 16 responsibilities serve ONE native student that is progressively taught using lesson datasets and assessed for earlier-skill retention. These domains are not alternative school years or independently trained student copies. A README-only reserved mechanism cannot be called working.

The **machine-readable source of truth** is [`architecture/modules.json`](../../architecture/modules.json). **Exactly 16 stable subsystem boundaries** are reserved by architecture; this is not a claim that all 16 are implemented. Nine native domains have initial code; the memory domain now has a **read-side-only** M001-R0 prototype (ten active entries total), and six domains remain reserved for the approved research/product roadmap.

## R2 read-side pattern comparisons (draft)

The memory domain now contains `continual.py` (observations/notes), `evidence.py` (conservative source claims/abstention), and `patterns.py` (read-only second-pass explanations). These are programmed baselines, not native semantic learning or continual checkpoint updates. Source/hash validation is mandatory before comparison. `tests/unit/test_pattern_comparison.py` and `tests/unit/test_pattern_cli.py` cover R2; see ADR 0008. No new top-level domain was created.

## M001 memory subsystem activation (draft)

The memory domain now has two narrowly tested read-side modules: `continual.py` (SQLite observations, notes, provisional candidates) and `evidence.py` (guarded rule-based source claims and questions). It remains **unimplemented as neural continual learning** and does not graduate G01/G02/G05. R1 adds no new domain and no changes to the original Transformer/checkpoints. Tests include `tests/unit/test_memory.py`, `tests/unit/test_evidence_reading.py`, `tests/unit/test_evidence_cli.py`, and the existing negative-case suite.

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
| Training | `training` | Implemented (scratch + exact **same-data** resume) | add separate K0→K1 *new-lesson* update on same weights, parent/child lineage, old-skill retention |
| Evaluation | `evaluation` | Implemented (byte metrics only) | K0 letter/case/ordering unseen exams; K1 new skill, all-prior retention, independent reasoning suites |
| Curriculum | `curriculum` | Reserved | per-subject lessons, prerequisite graph, K0 exam, diagnosis/remediation, competency-based promotion |
| Teachers | `teachers` | Reserved | licensed adapters, independent verification, token/cost audit |
| Concepts | `concepts` | Reserved | novel-combination transfer independent of memorization |
| Continual memory | `memory` | **Active: read-side-only prototype** | source-backed observation notes and provisional pattern links; actual prior-skill weight retention and checkpoint promotion remain unimplemented |
| Checkpoints/artifacts | `artifacts` | Implemented | parent/child accepted-checkpoint lineage, failed lesson rollback, source/data hash integrity, verified restore |
| Inference | `inference` | Implemented | no external teacher, reproducible standalone generation |
| Interfaces | `interfaces` | Implemented (CLI) | stable CLI; HTTP API only after security and model readiness |
| Orchestration | `orchestration` | Reserved | auditable jobs, approvals, resume and failure visibility |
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

## M001-R3: Native trained comparator (research-only)

The existing `training` domain now contains `reading.py`, which supplies mechanically generated self-supervised exercises from the local observation ledger to the **same canonical Transformer architecture**. This updates *scratch research weights* only and cannot advance the accepted F1 student lineage, demonstrate semantic understanding or bypass the Academy F2 prerequisite. The `trainer.py` exact-resume behavior, modeling/tokenization blob fingerprints and 16-domain boundaries remain unchanged. See ADR 0009 and [R3 evidence](../../research/m001-reading-validation/R3_REPORT.md).
