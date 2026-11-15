# Mentra delivery program — school-style continual learning with measurable gates

**Current owner decision — 2026-11-15:** V2 is the only active development track. V1 and its F-series qualification/G00–G08 delivery program are archived reference, not prerequisites or routine-work gates. Keep their code, tests, accepted checkpoints and evidence unchanged; do not extend them. The current [agent policy](../../AGENTS.md) permits direct commits to working branches and verified fast-forward integration; PRs are only for owner-requested review, with no independent reviewer required for routine work. Conflicting instructions below are historical. V2 checkpoint integrity, held-out separation and measured learning/retention requirements remain in force.


**Primary training instruction:** [Mentra Academy learning contract](LEARNING_CONTRACT.md) is binding. We educate **the same native student** sequentially via prerequisite lessons, examine unseen mastery and old-skill retention, promote only accepted checkpoints and steadily advance to sentences/paragraphs and advanced subjects. This choice is NOT a pending research decision. Research gates evaluate *performance/efficiency*, not whether agents should use a curriculum.

**Owner-confirmed mission:** build an independently trained general-purpose model that develops reusable conceptual understanding, handles practical reasoning and code, and may eventually learn more efficiently from targeted, validated lessons. **Status:** research and product ambitions, not demonstrated abilities. 

**Program issue:** [#46](https://github.com/Orchard254/Mentra-Ai/issues/46). **Machine-readable contract:** [`agents/program.json`](../../agents/program.json). **Subsystem boundaries:** [`architecture/modules.json`](../../architecture/modules.json). The 9 delivery gates below are *not* 9 new folders, 9 neural algorithms, or a reason to change the frozen 16-domain architecture.

## Fundamental product contract: Mentra learns continuously

The owner requires the **same evolving native Mentra student** to progress through a kindergarten-to-advanced curriculum, retaining and recombining previous knowledge. This is a **product behavior requirement, not an optional controlled curriculum research experiment**. Each lesson's new training starts from the prior student's verified weights, tracks a parent/child checkpoint lineage, measures mastery on unfamiliar inputs, and tests previously mastered lessons before promotion.

**Do not confuse checkpoint recovery with lifelong learning.** The current maintained trainer resumes only with the same training-data hashes and protocol; it does **not** yet accept verified *new-lesson training* on the same student. The first true learner implementation must distinguish those two modes, prevent silent reinitialization, and reject advancement if previous-skill regression exceeds preregistered limits.

Curriculum progression (**F0 readiness diagnostic → F1 input-conditioned rules → F2 copying → F3 formal comparisons → F4 transformations → K0 letters/case → K1 blending → K2 semantic meanings/relations → higher reasoning**) is the **binding official Academy sequence**, inspired by the owner's experience of Kenyan schooling. F0 grants no curriculum credit; F1–F4 require independent qualification and retention before K0. G01 now includes a real sequential lesson-transition demonstration. G02/G03 extend capabilities, G04 improves targeted teaching, and G05 measures a *higher standard* of multi-skill/no-old-labeled-rehearsal retention. G08 is about a scientifically superior efficiency claim—not permission to skip implementing continual learning.

**Implementation ownership:** existing `training`, `artifacts`, `curriculum`, `memory` and `evaluation` domain contracts under `architecture/modules.json`. No new unregistered source folders, separate models for each grade or numbered variants.

## Delivery gates and the proof to advance

| Gate | Result that matters | Acceptance evidence | Related issues |
|---|---|---|---|
| **G00 — Safe AI delivery** | An actual coding agent can change code safely | Independently verified agent-runner tests (source SHA, logs, exit codes), protected `main`, a real tested agent PR, independent review, audit and rollback; explicitly disclose GitHub Actions credit blockage | [#41](https://github.com/Orchard254/Mentra-Ai/issues/41), [#45](https://github.com/Orchard254/Mentra-Ai/issues/45) |
| **G01 — Native checkpoint** | A recoverable, separately executable model trained from random weights | Two reproducible native runs, verified new-lesson update from same trained weights, earlier-skill retention and recovery, checkpoint lineage/checksum + authorized restore, source/data/config cost record | To be scoped |
| **G02 — Foundational language** | Better verified language behavior than a weak micro-grammar | Licensed provenance, disjoint data, independently held-out reading/instruction tests, strong scratch control and honest multi-seed report | [#39](https://github.com/Orchard254/Mentra-Ai/issues/39) |
| **G03 — Concept relations** | Generalize from understood concepts rather than seen templates | At least two different concept families, unfamiliar combinations, alternate word order/surface forms, controls and fresh-seed testing | To be scoped |
| **G04 — Adaptive teaching** | Diagnose errors and teach missing knowledge efficiently | Independently checked teacher examples, equal-initialization/budget strong fixed/random controls, all-in teacher + student cost, replicated positive criterion | [#40](https://github.com/Orchard254/Mentra-Ai/issues/40) |
| **G05 — Continual knowledge** | Retain and reuse earlier learning when acquiring new skills | Five consecutive skills across two families, no old labeled rehearsal for that claim, retention and transfer vs scratch/isolated baselines, full storage/compute cost | To be scoped |
| **G06 — Reasoning and coding** | Solve useful unfamiliar tasks | Independent multi-step, reading, instruction and executable-code evaluation; baseline comparisons; trained weights with memory/latency/cost measurements | To be scoped |
| **G07 — Standalone beta** | An honestly scoped Mentra assistant usable without other models | Trusted checkpoint and model card, tested independent inference, limited-release safety/privacy and performance, owner consent for publication | To be scoped |
| **G08 — Advanced-learning qualification** | Reliable evidence for Mentra's distinctive data-efficiency and continual-learning claim | Independent adjudication, disjoint new seeds/task families, genuine all-in gains, retention and negative-case audit against strong controls | To be scoped |

**First real learner milestone:** F1–F4 qualifications precede K0; these curriculum prerequisites do not graduate G00–G08. G01 still requires actual K0 alphabet mastery and **new-lesson K0→K1 continuation on the same accepted weights**, including retained foundation and K0 skills. PR #74 validates F0-style diagnostic instrumentation but graduates no curriculum or delivery gate. Current exact same-corpus `--resume-from` is checkpoint recovery only and cannot advance between lesson datasets. G02/G03 continue the same student through language and meanings; G05/G08 have stronger qualification duties.

**Historical achievements:** V0.46-a2 mixed-pretraining had faster target acquisition in 6/6 completed paired seeds but 4/10 mixed runs incomplete and **total prior exposure much greater than scratch**; V0.45 had negative transfer on 10/10 paired seeds. V53/V54 reduced verifier queries in a synthetic protocol, not end-to-end neural training cost. Preserve the scoped learning-speed and reuse improvements as design evidence without claiming that overall lifelong-learning efficiency is solved. See [research evidence index](../../research/INDEX.md).

**G07 can be achieved without G08.** A useful, honestly described beta must not be held hostage by an unproven scientific breakthrough. G08 is a **stronger claim**; it depends on G04, G05 and a useful product baseline. A failure in G04/G05 does not justify marking G08 complete or pretending the science has succeeded.

## Agent work items — 27 deliverables across the nine goals

Each gate is split into **three separately reviewable work items** in [`agents/program.json`](../../agents/program.json), identified as `G00.1` through `G08.3`. They are not 27 empty folders or prematurely created GitHub issues. Agents open a scoped issue only when a work item is ready, add source and tests to the existing responsible modules, and deliver a PR with evidence.

| Gate | Work item 1 | Work item 2 | Work item 3 |
|---|---|---|---|
| G00 | Run independently verified tests in a trusted agent environment | Protect `main` and privileges | Demonstrate real AI-agent PR workflow |
| G01 | First qualify F1–F4; then train/examine K0 on continuing weights | Prove K0→K1 new-lesson continuation + foundation/K0 retention | Backup and restore accepted weights |
| G02 | License and partition graded language lessons | Independent exams for language progression | Continue and audit same student checkpoint |
| G03 | Teach verified text-world concepts | New relational/compositional exams | Continue same student and check old skills |
| G04 | Optional checked teacher adapter | Diagnostic lesson selection | Matched-cost adaptive comparison |
| G05 | Five-skill retention portfolio | Selective knowledge-reuse learner | Independent continual-learning confirmation |
| G06 | Reasoning and coding evaluations | Bounded native model improvements | Independent capability report |
| G07 | Package offline standalone model | Safety, model card and reliability gates | Owner-approved honest beta |
| G08 | Lock separate scientific confirmation | Independent replication | Publish qualification or negative result |

**Progress accounting:** the gate is not passed merely because all three related issues are closed. Its independent scientific/product acceptance evidence must be evaluated and signed off. More work items can be added **inside the existing subsystem** if a gate exposes a real new blocker; task identifiers and source filenames are not interchangeable.

## Dependency graph

```text
G00 — safe issue → code → tested PR
 |
G01 — original model, real weights, durable checkpoint
 |\
 | \____ G03 — concept relationships → G04 — adaptive lessons → G05 — continual reuse
 |
 G02 — language competence → G06 — reasoning & coding → G07 — independent beta
                                                        \        /
                                                         G08 — qualified advanced learning
```

(The actual dependency IDs are authoritative in `agents/program.json`; the diagram is illustrative.)

**Work that may proceed in parallel:** specifications, dataset license review and local experiments without protected tests or spending. Agents may draft work for a later gate before G00 if review is possible; they **must not bypass** the unverified release/merge/security controls to call that gate passed.

## How an agent works inside a gate

1. **Select:** Read `AGENTS.md`, `architecture/modules.json` and `agents/program.json`. Pick the earliest *unblocked* gate and a narrowly scoped issue. Do not self-assign an entire gate as one 3,000-line PR.
2. **Pre-register:** Write the behavior and failure criteria *before implementing/training*: exact datasets, tests, measured capability, baseline, permitted cost and protected evaluation boundary. For exploratory science, allocate development seeds and preserve separate sealed confirmation.
3. **Implement:** Touch only the responsible canonical modules; add focused unit, integration, safety and architecture tests where appropriate. Preserve tokenizer/model/checkpoint compatibility or write an ADR plus compatibility migration.
4. **Verify:** Run actual code and record command output, commit SHA, weight SHA, dataset provenance, meaningful independent held-out accuracy, time, tokens, teacher calls, parameter budget, and negative cases. Passing pytest alone does **not** certify AI intelligence.
5. **Review:** Independent agent/reviewer checks evidence and failed cases, contamination, cost, security, model provenance and rollback. Merge only under enforced repository controls; no unsafe direct pushes.
6. **Graduate:** Only after all gate-specific evidence passes, link the final PR, tests, reports, checkpoint and independent reviewer decision to its issue. A milestone isn't passed because a task was closed, a report was written, or a demo looked plausible.
7. **Continue:** Move to the next available dependency-unblocked gate. Do not force the product track to wait on speculative research.

### What if a stage fails?

A failed experiment is valid research evidence. Do not conceal it, repeatedly tune to a sealed test, or simply add training data until a score rises.

- **First failure:** classify error (data, capacity, optimization, leakage, incorrect evaluation, representation) and test one falsifiable repair on development data.
- **Second distinct complete failure:** pause that hypothesis, produce a root-cause report, compare alternatives and request independent technical design review before additional costly retries. Gate remains **not passed**.
- **Scaling decision:** use available CPU/free-authorized Colab before any paid GPU. Owner approves all paid services and secret access. Experiments with impossible success criteria may be reprioritized rather than retried forever.
- **Parallel product path:** progress G06/G07 using G02 even if G04/G05 are negative; restrict advanced-learning claims until G08.

## Test strategy at two levels

**Per subsystem:** fast unit/contract tests covering all 16 registered boundaries as they become implemented; cross-module integration tests for model → train → save → load → generate; architecture tests to prevent arbitrary modules/names/imports; separate privacy, contamination, malicious data and checkpoint safety cases.

**Per learned capability:** independent data splits, out-of-distribution variations, preregistered strong baselines, repeated fresh seeds and a protected final evaluation. Do not equate unit-test coverage with generalized intelligence.

**Agent authority:** agent owns all source, Git operations, test writing, documentation and research code. Owner handles API keys, account connections, physical resources and explicit spending or publication approval. Automatic unattended coding still requires a verified connected agent runner, not only repository instructions.

## Operating status — November 12, 2026

The 16-domain architecture is merged; **9 are initial implementations, 7 are reserved**, none is an advanced learning claim. G00 is **not completed**: `main` is not protected. The owner confirmed GitHub Actions credits are exhausted, so its hosted jobs execute zero steps. A trusted agent runtime can run the required commands with independently reviewed logs; never pretend hosted CI is green or require payment. The first agent PR must remain under supervised review until protection is enforced. The native model can train in local smoke tests, but an independently backed-up and scientifically qualified production checkpoint is not established. G01–G08 remain unqualified. Current issues [#41](https://github.com/Orchard254/Mentra-Ai/issues/41), [#45](https://github.com/Orchard254/Mentra-Ai/issues/45), [#39](https://github.com/Orchard254/Mentra-Ai/issues/39), and [#40](https://github.com/Orchard254/Mentra-Ai/issues/40) remain the bounded active backlog.

**Important:** This program should prevent endless refactoring and unbounded research PRs. It sets clear gates and preserves negative results; it does **not** guarantee that any particular scientific hypothesis will eventually succeed.
