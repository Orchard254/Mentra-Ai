# Mentra delivery queue (GitHub issues are the operational source of truth)

## Current V2 execution order — 2026-12-22

The permanent V2 architecture is settled. Do not reopen architecture selection, create another trainer, create a replacement model, or introduce a fallback lineage.

**One student:** the existing accepted V2 student, 4,458,752 parameters, frozen 4,096-token byte-BPE, 8,192-token context. The existing foundation checkpoint is the same parameterization before its approved context extension.

**One curriculum:** letters → sentences → stories → paragraphs → reasoning → metacognition. Dataset 01 teaches the six reasoning phases; the QUEST/metacognition stage follows it. The 40 subject domains are coverage inside the reasoning stage.

**One engine and ledger:** all lessons use the native document schema, frozen tokenizer, shared training.language trainer, training.continuation lesson boundary, 15% prior-lesson rehearsal, exact same-run recovery and the single curriculum acceptance ledger. Lesson-specific losses are options in this shared trainer. A rejected candidate leaves the accepted parent as the same student; it does not create a backup student.

### Active sequence

1. Finish the canonical Dataset 01 authoring handoff: audit the original archive and source workbooks, incorporate the 40-domain workbooks as new TRAIN examples only, preserve the existing DEVELOPMENT and SEALED splits, and validate factual accuracy, template diversity, source isolation, phase completeness and the 8,192-token limit.
2. Convert the approved DOCX source workbooks into the native 18-field JSONL document format and update the same canonical curriculum data, manifest and hashes. DOCX files remain review/source material; JSONL is the training input.
3. Continue the existing accepted student through the shared trainer using the phase-balanced six-phase objective. Keep the frozen tokenizer and 15% rehearsal.
4. Assess the candidate on the preregistered DEVELOPMENT and independent transfer/retention probes. Keep SEALED material private and diagnostic-only.
5. Accept the child checkpoint only through the existing hash-bound qualification and ledger review. If it fails, retain the accepted parent and correct the evidenced fault within this same architecture.
6. After reasoning is accepted, proceed to the QUEST/metacognition lesson on the same student and lineage.

Do not run parallel-model comparisons, refit the tokenizer, change the parameter count, create another root, or retry the curriculum from a backup workflow. Engineering tests verify the one implementation; they are not alternative learning programmes.

**Current owner decision — 2026-11-15:** V2 is the only active development track. V1 and its F-series qualification/G00–G08 delivery program are archived reference, not prerequisites or routine-work gates. Keep their code, tests, accepted checkpoints and evidence unchanged; do not extend them. The current [agent policy](../../AGENTS.md) permits direct commits to working branches and verified fast-forward integration; PRs are only for owner-requested review, with no independent reviewer required for routine work. Conflicting instructions below are historical. V2 checkpoint integrity, held-out separation and measured learning/retention requirements remain in force.

### Resolution note (2026-11-15 decision) — read before the historical sections below

This file records both the active V2 track and the archived V1 program. The
2026-11-15 decision above governs: **V2 is the only active track.** All F-series
qualification status (F1 accepted, F2 not qualified), G00–G08 gate status and
"official progression" / "mission lock" / "Priority" text below describes the
**archived V1 program** — it is historical reference and the statement of the
learning-integrity method, **not** a current blocker or sequence for V2.

- No stage or gate below blocks V2 dataset or lesson work. The *method* —
  one continuing student, preregistered held-out exams, prior-skill retention,
  immutable checkpoint lineage, honest costs — remains in force for V2
  ([`AGENTS.md`](../../AGENTS.md)).
- All historical verdicts, results, hashes and failed/inconclusive findings are
  preserved verbatim; only the active/archived framing is clarified here.
- Active V2 lesson selection is governed by the current owner task and
  [`AGENTS.md`](../../AGENTS.md), not by the V1 sequence below.


**Archived V1 mission lock (historical reference):** [Mentra Academy learning contract](../../docs/product/LEARNING_CONTRACT.md) recorded the V1 progression: **F0 readiness diagnostic → F1 input-dependent rules → F2 identity/copying → F3 formal comparison/operation selection → F4 transformations → K0 alphabet → K1 blending → K2 semantic meaning/relations → sentences/paragraphs.** F0 was engineering evidence only, never Academy credit. F1–F4 and K0 onward required preregistered independent mastery and retention on **one continuing accepted student lineage**, with immutable parent/child hashes. Research-only results, public development scores and PR closure never constitute promotion. That integrity method still applies to V2; the stage sequence and delivery-program gates do not.

## Program scope and current gate

**Strategic program:** [Issue #46](https://github.com/Orchard254/Mentra-Ai/issues/46) · [Nine milestone gates](../../docs/product/DELIVERY_PLAN.md) · [Machine-readable evidence/dependency contract](../program.json). These goals are not additional source folders. An agent must declare the gate in each PR and attach the independently checked graduation evidence before moving to the next unblocked gate.

**Archived V1 gate status (historical, not a V2 blocker):** G00 was recorded as NOT passed. [Issue #45](https://github.com/Orchard254/Mentra-Ai/issues/45) required verifiably executed tests (trusted agent runtime accepted while GitHub Actions credits are exhausted) and protected `main`; [Issue #41](https://github.com/Orchard254/Mentra-Ai/issues/41) required a real connected AI coding runner. These controls are preserved as historical records and do not gate V2 work, which follows [`AGENTS.md`](../../AGENTS.md) local-verification and fast-forward policy.

**Program rule:** One small issue/PR at a time, explicit success measurements and negative results, two distinct failed research approaches then independent design review, no paid resource use without authorization. Product and research have separate qualification tracks; a useful product beta may not claim G08 achievements.

## Completed — foundation, 2026-11-12

- **MENTRA-001:** clean professional native model package, checkpointed training and exact same-protocol CPU resume, independent inference, CLI, tests, agent rules and fixed historical research snapshot. Source is merged into `main` as [PR #38](https://github.com/Orchard254/Mentra-Ai/pull/38). This is engineering readiness, not useful general-purpose intelligence.

- **Learning-readiness probe (development diagnostic, no Academy credit):** the native student learns one small oracle-verified input-dependent mapping on unseen operands (held-out examination 64/64, terminated answers 64/64, constant-label control 1/64), and the harness separates three states - `learned_mapping`, `memorized_only` and `failed_training` - with an injected no-update run proving the failure path is reported. Contract [`agents/tasks/READINESS.md`](READINESS.md), report [`research/learning-readiness/REVIEW.md`](../research/learning-readiness/REVIEW.md), merged in [PR #74](https://github.com/Orchard254/Mentra-Ai/pull/74) (`main` @ `30e9afa`). This validates the instrument used to read the relationship protocols; it certifies no curriculum skill and graduates no gate.

- **Failure diagnosis (prerequisite for F1-F4, no certification):** the archived failures were re-measured with the readiness instrument of PR #74 plus a retention-aware classifier. Training never failed (0 of 47 attempts); memorisation without generalisation is real but rare (the comparison-repair SAME lesson, and the SAME checkpoint the relation work rests on, whose hard category fails while its aggregate is 0.98-0.99); **forgetting is the largest effect and the old gates missed it** - the position1 remediation was recorded PASSED while the SAME skill fell 0.99 -> 0.83 and `combine` 1.00 -> 0.88, because the replay quota omitted both; and 23 of 33 failures were a single wrong answer inside a 16-row category. At 128 fresh items per category the best students are at 0.9375-0.945 on the one hardest comparison category. Contract [`agents/tasks/FAILURE_DIAGNOSIS.md`](FAILURE_DIAGNOSIS.md), report [`research/failure-diagnosis/REVIEW.md`](../research/failure-diagnosis/REVIEW.md). Recommended next experiment: **N1 - F1 qualification** with a scale-adequate, independently withheld examination and the readiness verdict applied.

- **F1 qualification (N1) — conducted 2026-11-12, independently confirmed, officially accepted as the first student:** the preregistered F1 competency (`CODE <operand>=` → the code of the operand's first symbol, arbitrary partition, answer alphabet outside the input alphabet) reached **1.000/1120** on the withheld development examination in all three student seeds, and **1.000/1120** again on a separate frozen independent confirmation examination (seed 20261115, frozen before any candidate was scored on it), with fully terminated answers, fully verified readiness verdicts, zero declared prior-skill inventory, a passing retention-aware classifier and all controls failing. The owner review of PR #79 found three fail-open machinery defects (qualification predicate ignored controls; missing comparator could pass; `best_val_loss=0.0` saved; unsafe F2 parent path) - all repaired, with the development protocol re-run (weights bit-identical; checkpoint provenance now measured) and an independent frozen confirmation required for acceptance. Runs preserved: `evidence/attempt1/`, `evidence/amended-run2-*`, current `evidence/` (development) and `research/f1-confirmation/evidence/` (frozen confirmation). Contract [`agents/tasks/F1_QUALIFICATION.md`](F1_QUALIFICATION.md), report [`research/f1-qualification/REVIEW.md`](../research/f1-qualification/REVIEW.md). PR #79 merged as `9760cbb`; the owner approved acceptance in [issue #80](https://github.com/Orchard254/Mentra-Ai/issues/80) and the first checkpoint — `F1/CODE-20261112`, accepted artifact digest `26dfe6a9…`, weights `ee76ca7a…`, parent `null` — was written, independently verified (weight fingerprint unchanged) and pinned in hash-only manifest [`research/f1-acceptance/acceptance-manifest.json`](../research/f1-acceptance/acceptance-manifest.json); continuation now fails closed unless a parent is listed there (`research/f1-acceptance/REPORT.md`).

## Archived V1 Priority 1 — real AI-agent execution (historical)

[**MENTRA-004 / Issue #41**](https://github.com/Orchard254/Mentra-Ai/issues/41): connect an authorized issue → code → tests → review → PR pipeline. Demonstrate an actual autonomous coding change with audit/rollback. **Do not assume that adding AGENTS.md runs agents automatically.** User actions: only external authorization or spending approvals.

## Archived V1 Priority 2 — qualify foundations before K0, then sequential lesson updates (historical)

**Archived V1 learning work (historical record — not active V2 work):** F1 was officially accepted in V1 (issue #80; first accepted V1 student, lineage root `F1/CODE-20261112`). **F2 (copying, N2) was executed 2026-11-12 under issue #82 and is NOT qualified:** all three replay arms pass F1-retention (1.0000/1120) and termination but every one fails the `length:5` bar (.9325/.9250/.8825, requirement ≥ .95), one also `length:6` (.9000); 0 of 3 replay seeds pass (rule needs 2); F1 collapses to exactly 0/1120 without replay (replay arms retain 1.0000); matched-budget scratch scores .8769; the accepted F1 parent remains the lineage root, byte-identical, and no acceptance is implied. Evidence/report/review: [`research/f2-qualification/`](../research/f2-qualification/REPORT.md) (results.json LF `d55c7b94…`). **V1 historical decision record:** no frozen F2 confirmation was to be opened on this evidence; any reworked V1 F2 attempt would require a newly preregistered amendment or design review; F2 acceptance remained a separate owner decision. The F2 examination design was corrected before the run (PR #81 B2); the verifier fails closed without the manifest (B1); the scorer budget is lesson-aware (B3). These records are preserved unchanged and do not gate V2. PR #74 remained an engineering diagnostic, not a promoted student.

**Archived V1 learning sequence:** F1 input-dependent learning → F2 copying → F3 formal comparisons/routing → F4 transformations, with per-skill and per-category exams before advancement to K0. Earlier development candidates and publicly tuned results remained **unpromoted** in V1. A failed stage blocked V1 official progression; research-only probes could continue without graduation. This sequence is historical reference; the integrity method carries to V2, the stage gate does not.

[**Archived V1: Mentra Academy / Issue #51**](https://github.com/Orchard254/Mentra-Ai/issues/51) + **G01.2** were required **after V1 foundation qualification**: independently examine K0 alphabet learning, implement new-lesson continuation distinct from exact same-corpus resume, then show K0→K1 on the same accepted student with K0 **and foundation** retention. These are historical V1 requirements; V2 instead uses its own new-lesson continuation path and is governed by [`AGENTS.md`](../../AGENTS.md). Neither documentation edits nor diagnostics graduate a gate. Use bounded supervised PRs.

## Archived V1 Priority 3 — licensed lesson data and language foundation (historical)

[**MENTRA-002 / Issue #39**](https://github.com/Orchard254/Mentra-Ai/issues/39): curate small licensed and diverse train/diagnostic/val/test sets with provenance and leakage controls, then train/evaluate real text-language capabilities on the native student from scratch. Report sample/compute/time costs and failures. Do not spend cloud money without authorization.

## Archived V1 Priority 4 — optional efficiency improvements to the Academy learner (historical)

[**MENTRA-003 / Issue #40**](https://github.com/Orchard254/Mentra-Ai/issues/40): improve the **already-required** prerequisite-based Academy teaching using independently verified answers, targeted diagnostics, untouched final tests and honest total-cost comparison with strong fixed/random controls. Don't reinterpret this comparative task as asking whether to adopt curriculum learning; that decision was made by the owner.

## Review cadence

One small PR per issue or bounded issue subsection. Update linked issue after a verified merge. Keep progress tied to **working student capability**, not numbers of commits or papers. If GitHub-hosted CI is unavailable, report that separately and run all required local checks. Preserve archived evidence at fixed SHA `606169f40461ac0fc3e27b7f38beade5edcd1df1`.

## V2 implementation queue — issue #143

Issue [#143](https://github.com/Orchard254/Mentra-Ai/issues/143) selects a new native
language-model lineage; [ADR 0007](../../docs/architecture/adr/0007-native-language-student.md) records its fixed
architecture, compatibility boundary and proposed separate V2 curriculum amendment.
Issue #144 PR A must be reviewed before tokenizer/model implementation (B1/B2).
Then implement #145 → #146 → #147 → #148 with local tests and separate reviewed PRs.
This queue does not promote V1 F2, transfer V1 F1 mastery to V2, pass G00 or create
a canonical V2 checkpoint. Existing evidence and accepted V1 records remain pinned.
