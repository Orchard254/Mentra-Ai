# Mentra — instructions for all AI coding agents

These rules are mandatory for agents working in this repository. Read the README, product vision, architecture, active task and prior ADRs before changing code. **The project owner does not write code.** Do not delegate coding, CLI repairs, package installation, Git operations, test fixes or documentation tasks to the owner. Ask them only for actions that genuinely require account access, credential approval, physical hardware or expenditure consent.

## Mission and boundaries

- Build an **independent, general-purpose neural AI model** trained from the project's own initialization. Investigate whether adaptive, verified teaching improves reasoning and data efficiency. This is an unproven hypothesis, not a release claim.
- The production student does not depend on a remote LLM API. External teachers may generate *candidate* lesson data, subject to independent verification and licensing.
- Source of truth for running code: `src/mentra/`. Source of truth for past evidence: `research/INDEX.md` plus its fixed archive commit. Do not reintroduce 70+ experimental modules into the active package.
- The original model and tokenizer were moved **byte-for-byte** from the archive. Architectural changes require an ADR and clean baseline comparison, not unreviewed replacement.

## Stage-gated delivery program (required)

The strategic delivery plan is [`docs/product/DELIVERY_PLAN.md`](docs/product/DELIVERY_PLAN.md) and the machine-readable dependency/evidence contract is [`agents/program.json`](agents/program.json); [program issue #46](https://github.com/Orchard254/Mentra-Ai/issues/46) coordinates the work. **The 9 delivery gates are NOT 9 new software modules.** Keep the existing 16-domain architecture frozen unless an approved ADR and migration tests justify changing it.

Before accepting an issue, identify its G00–G08 gate and dependency status. Pre-register measurable success, cost, baselines, failed-case behavior and test/data splits before model experiments; do not treat closed issues, tests passing or reduced training loss as proof of intelligent learning. An independent reviewer must confirm required evidence to graduate a gate. Work on the G02→G06→G07 product path can continue when the G04/G05 research path stalls, but do not claim advanced-learning superiority until G08 qualifies.

After two distinct complete failed approaches to the same hypothesis, pause and record a design review with alternatives instead of unbounded retries or sealed-test tuning. Never require owner-written code, and never enable paid training without explicit approval.

## Work contract — one bounded outcome per PR

1. State the hypothesis/bug, acceptance criteria and relevant files in a tracked issue or `agents/tasks/` task contract. Write an ADR for architectural changes.
2. Work in `feat/`, `fix/`, `refactor/` or `research/` branches. Do not mix feature work with mass historical archive migration.
3. Add regression tests **before** or with behavior changes. Tests must test real native neural state when the behavior involves training, loading, freezing, gradients, or replay.
4. Run locally: `python -m pip install -e '.[dev]'`, `mentra doctor`, `pytest -q`, and relevant targeted trials. Record exact commands, source commit, environmental constraints and outputs. GitHub Actions credits are currently exhausted (owner confirmed 2026-11-12), so hosted CI may run zero steps. Execute tests in a trusted local/agent environment; attach exact commands, source SHA, environment, exit codes and full evidence, and obtain independent review. Do not call that a passing hosted CI run. Do not pay for CI or grant unattended merge until protected `main` and real agent-review gates are verified.
5. No PR without a clear diff, test record, risk assessment and rollback description. Review against the task's acceptance criteria. Do not equate more lines/commits with improved AI capabilities.
6. On merge, update the task status and architecture/evidence documents. Never silently change official training protocols or previously adjudicated results.

## Training and research integrity

- Separate **train**, **adaptive diagnostic**, **validation**, and **sealed final test** data. Adaptive teachers may see diagnostic errors but **never** final tests. Do not use protected historical seeds merely to speed iteration.
- Always report scratch baselines, trained parameter count, training tokens/labels, optimizer steps, total teacher/synthetic-data generation cost, hardware time, evaluation coverage, new-skill retention and additional storage.
- Verify generated arithmetic using a deterministic oracle; verify science, law and medical statements with independent trusted sources. Never treat a teacher's explanation as ground truth.
- A narrow template test, copied text, lower loss or preserved frozen adapter is **not** proof of understanding, compositional reasoning or lifelong learning.
- Save failure records; choose scaling investments based on repeated, independent success.

## Security and operations

- Never commit secrets, credentials, private training data, generated weights, large binaries, notebook outputs, temporary artifacts or proprietary teacher outputs without explicit licensing and approval.
- Do not enable billing, start paid GPU jobs, deploy externally, publish model weights or upload private user data unless the owner explicitly authorized that external action and cost.
- Use `torch.load(..., weights_only=True)` only on trusted checkpoints, strict state dicts and explicit schemas. No arbitrary code execution for checkpoint loading.
- Checkpoint binaries belong outside Git; store SHA-256, training config, provenance and verified backup location. **Never claim the missing historical V0.3 binary is in Git.**
- Keep `archive/pre-rebuild-2026-11-12` unchanged. Old research is preserved, not a collection of modules to import into production.

## Code quality

- Python 3.10+ typed boundaries, focused modules, no global network/file side effects at import, errors fail closed, deterministic CPU tests, and reproducible CLI flags.
- Add dependencies only when needed; document license and why. Keep tests fast and non-GPU in CI; run expensive jobs only from explicitly approved training environments.
- **Focused file size:** keep maintained Python source files under 400 physical lines. Split cohesive functions by durable responsibility; do not suppress the layout tests or rename a module with a version number to evade the guard.
- **Stable subsystem contracts:** before any source change read `architecture/modules.json` and `docs/architecture/MODULES.md`. Extend an owned domain; never add new flat `src/mentra/*.py` modules, numbered, dated, experiment or agent-named source files. Activate reserved domains only with behavior and independent tests. Architecture test failure is a blocker, not an invitation to weaken tests.
- Keep the top-level clean. Model code in `src/`, tasks in `agents/`, evidence in `research/`, docs under `docs/`, tests under `tests/`.
- Never change commit history with force-push or delete archived research solely to make the repository appear smaller.

## If blocked

Implement what can be independently verified; record exact blockers and next agent actions. **Never fabricate** model weights, evaluation outcomes, CI runs, credentials or repository state. The owner should receive a decision-oriented progress summary, not instructions to manually code.
