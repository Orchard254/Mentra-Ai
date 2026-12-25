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

| Mechanism | Canonical folder | Current implementation | Remaining boundary |
|---|---|---|---|
| Data and provenance | data | 18-field native documents, authorization/hash/split validation, legacy and Appendix F2 reasoning-schema adapter; strips validation_review and preserves ordered loop-back phase spans | Continue authoring and reviewing verified lessons; keep human Accept/Reject and sealed-test controls |
| Tokenization | tokenization | Frozen 4,096-token byte-BPE with byte-exact round trips and source receipts | Vocabulary remains frozen for this student lineage |
| Neural model | modeling | One native decoder-only Transformer, RoPE, RMSNorm, SwiGLU and tied embedding/head | Production parameterization remains locked; no parallel model |
| Training | training | One shared next-token trainer, phase-balanced reasoning objective, exact recovery, persisted learning-control state and 15% prior-lesson replay | Controller actions are bounded; candidate selection never moves the latest recovery pointer |
| Evaluation | evaluation | DEVELOPMENT loss, phase/domain diagnostics, loss-trend diagnosis, hash-bound v3.0/v2.5 reasoning readiness and reviewed phase and handoff competence, independent transfer/retention and final SEALED comparison | Training diagnostics recommend next-lesson targets but do not certify mastery or tune on SEALED data |
| Curriculum | curriculum | One accepted-checkpoint ledger, parent/child decisions and fail-closed qualification checks | Extend verified lesson coverage within the existing progression |
| Teachers | teachers | Provider-neutral decisions and verified teaching-target contracts | Teacher decisions cannot bypass student evaluation or ledger acceptance |
| Concepts | concepts | Reserved | Activate only when a tested capability needs this stable responsibility |
| Continual memory | memory | Reserved | Retention/replay currently belongs to shared training and evaluation; do not create a separate student memory workflow |
| Checkpoints/artifacts | artifacts | Strict native V2 safe loading, hashes, immutable checkpoint saves and restore | Preserve accepted lineage and verified recovery |
| Inference | inference | Native-student generation; Phase 6-only gate for reasoning-exposed checkpoints; isolated opt-in copy/binding readouts | Withhold intermediate phase text; specialized readouts cannot bypass the reasoning path |
| Interfaces | interfaces | One public mentra v2 command surface for smoke, continue, recover, review, evaluate and generate | Do not reintroduce legacy V1 commands |
| Orchestration | orchestration | Bounded teacher/student/evaluator coordination and auditable traces | Expand only when needed by the one lesson lifecycle |
| Observability | observability | Reserved | Add independent operational measurements when required |
| Governance | governance | Reserved | Add rights/privacy/release controls when required |
| Infrastructure | infrastructure | Hardware diagnostics and real gradient-update feasibility probe | Hardware reports must use measured model parameters and actual device evidence |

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
