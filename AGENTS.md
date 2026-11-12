# Mentra — instructions for all AI coding agents

These rules are mandatory for agents working in this repository. **Read `docs/product/LEARNING_CONTRACT.md` first**, then the README, product vision, architecture, active task and prior ADRs before changing code. The Academy contract is the canonical owner-approved behavior; conflicting older task phrasing is superseded. **The project owner does not write code.** Do not delegate coding, CLI repairs, package installation, Git operations, test fixes or documentation tasks to the owner. Ask them only for actions that genuinely require account access, credential approval, physical hardware or expenditure consent.

## Mission and boundaries

- Build **one original project-owned neural student that learns continuously through progressive lessons**: kindergarten symbols → composition → words/meaning → relations → sentences/paragraphs → increasingly advanced subjects. This is a mandatory training design, **not an optional research hypothesis**. New lessons update the **same evolving weights**; promotion requires unseen new-skill mastery **and prior-skill retention**. Whether it learns more efficiently than strong baselines remains an unproven performance claim.
- The production student does not depend on a remote LLM API. External teachers may generate *candidate* lesson data, subject to independent verification and licensing.
- Source of truth for running code: `src/mentra/`. Source of truth for past evidence: `research/INDEX.md` plus its fixed archive commit. Do not reintroduce 70+ experimental modules into the active package.
- The original model and tokenizer were moved **byte-for-byte** from the archive. Architectural changes require an ADR and clean baseline comparison, not unreviewed replacement.

## Critical novice-learning guard: no assumed English, alphabet, or case

**Binding [ADR 0005](docs/architecture/adr/0005-novice-pattern-prerequisites.md), [ADR 0006](docs/architecture/adr/0006-relational-foundations-before-language.md) and machine plan:** datasets/academy/foundation/lessons.json; enforced by src/mentra/curriculum/planner.py. Start from what the student can **demonstrate**, not what an adult teacher expects it to know. The order is **K0.P0 copying → K0.P1 SAME/DIFFERENT → K0.P2 ordered JOIN → K0.P3 REVERSE/REPEAT → K0.P4 symbolic relations → K0.A0 alphabet order → K0.A1 alphabet size 26 → K0.A2 uppercase/lowercase → K1 words**. Teach operation notation by explicit examples, not by assuming the student understands the English words COPY, SAME, JOIN or REVERSE. P0 is copying calibration and **not** abstract pattern discovery. P1 is a SAME/DIFFERENT **research-only same-weight trial**, with balanced labels, novel pair cohorts and old-skill retention; no stage graduation is implemented.

**Mandatory review questions for every lesson and dataset:** What can this student already read? Does the exercise secretly require English, arithmetic, question conventions, case, or other untaught ideas? Is the target evidence of copying, a frequency shortcut, a memorized phrase, or a new relationship? Which independently verified prerequisite checkpoint authorizes the lesson? What novel contrast and no-hint test falsifies a fake pass? Record the answers in the PR. No prerequisite evidence → no promotion. The original 495-example English K0 dataset is **premature research material**, not first-lesson data. A 0/20 single-skill diagnostic and constant "uppercase" behavior prompted this correction. Old academy-train now requires explicit --research-only; it cannot auto-accept knowledge. Do not resume the abandoned case-first PR.

## Non-negotiable lesson-by-lesson execution contract

**Read and follow [`docs/product/LEARNING_CONTRACT.md`](docs/product/LEARNING_CONTRACT.md) before designing ANY training dataset, model continuation, evaluation, curriculum, memory or teacher mechanism.** Default to one bounded lesson and an independently prepared examination, not a giant shuffled corpus. Start with K0.P0 raw symbol observation and follow the strict novice-stage prerequisites before English letter questions; require an actually trained native checkpoint and preregistered per-skill held-out examination before moving to K1 blending, then K2 meaningful relations, and eventually original paragraphs. A proposed ≥95% accuracy per K0 skill family is **not a passed exam**.

**Critical gap:** `--resume-from` currently resumes **the same corpus** only; no maintained, validated operation yet continues training on a *different lesson dataset*. Agents must implement a separately auditable new-lesson path preserving prior weights and parent/child hashes, while keeping exact same-run resume checks strict. Always verify real optimizer updates, post-lesson new-skill transfer and pre/post retention. On regression, do not promote the candidate checkpoint. An optimizer reset at a lesson boundary is permitted when declared; a hidden student-weight reset is forbidden. Optional replay is allowed if disclosed and measured; G05's no-old-label claim is a stronger independent criterion.

**Historical achievement rule:** The archive includes controlled positive knowledge transfer and reduced *target acquisition steps* in some studies, and reduced verifier-query costs in others. Preserve those gains and use them to inform engineering. Report **all-in** learning costs and the scope of the result, not either blanket denial of progress or unsupported scientific breakthrough. V0.46-a2 completed mixed-pretrain runs were faster on target acquisition (6/6 completed) but verdict remained inconclusive (4 incomplete, heavy prior cost); V0.45 showed negative transfer (10/10 seeds). See the contract and fixed archive.

## Required classroom-style teaching methodology

**Mandatory distinction between demonstrating reuse and teaching an operation:** `m + a → ma`, then `ma + ma → mama` illustrate *reuse of known symbols and an earlier constructed unit*. They do **not**, by themselves, establish that a student learned a general algorithm. Teach ordered combination with **many verified, varied examples**, guided partial answers and faded hints; then verify unfamiliar combinations and prompt variations on protected exams. Compare a K0-mastered student's K1 acquisition against fair controls and report marginal **and all-in** learning cost, plus K0 retention. Never report training-example copying as abstraction.

**Contrast with corpus-first LLM training accurately:** Mentra must begin with prerequisite lessons, not demand indiscriminate large-corpus next-token pretraining before K0. The intended difference is the mandatory teaching/progression/evidence loop, **not** a ban on Transformers, gradient-based learning or all text next-token objectives. Other LLMs can also use curricula; do not make false novelty claims. See the contract's foundational distinction.

At the beginning, examples are raw symbol demonstrations without English instructions. Once notation is independently taught, use **worked examples → guided missing-element exercises → progressively independent unseen tasks → corrective feedback → mastery exams**. Explain errors with a different **verified, well-structured example** when the original fails. After a lesson reaches mastery, **apply** the skill in later tasks instead of endlessly drilling the same basics; periodically test retention and provide remediation if actual forgetting occurs. Measure **relearning cost** separately from initial acquisition cost.

**Do not confuse supervised correction and reinforcement learning:** supervised targets/loss train correct examples; RL requires a chosen verifiable reward/action setup. No coercion or corporal-punishment analogies. Agent-produced or optional third-party LLM-produced lesson material requires independent verification, dataset rights and protected examination separation. See [the Academy learning contract](docs/product/LEARNING_CONTRACT.md).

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
- A narrow template test, copied text, lower loss or preserved frozen adapter is **not** proof of understanding, compositional reasoning or lifelong learning. Conversely, verified task-limited transfer and fewer target-acquisition steps **are real scoped results** and must not be dismissed or exaggerated. Keep post-pretraining steps, total data/compute and time separate.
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
