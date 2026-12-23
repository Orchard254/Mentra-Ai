# Mentra — instructions for coding agents

## Current owner decision — 2026-11-15

**V2 is the only active development track. V1 is archived.** This decision and the
workflow below supersede conflicting PR, reviewer, milestone and F-series
instructions in older documents, task files, issue descriptions and templates.
Read this file first, then the README, the current scope of
[`docs/product/LEARNING_CONTRACT.md`](docs/product/LEARNING_CONTRACT.md), the V2
architecture and the current user task.

The owner does not write code. Agents implement, test, document and integrate
routine work. Ask the owner only for genuinely missing account access, credentials,
physical hardware, spending authorization or a product decision.

## Routine development and integration

**Owner decision — 2026-12-23: `main` is the sole active development branch.**
Do not continue development on former feature branches or create a new working
branch for routine work. Existing branches are historical references only.
A branch may be created for an explicitly owner-requested exception.

1. Start from the latest remote `main`; check its exact SHA and preserve unrelated
   work. Implement and test in a clean local checkout without creating another
   remote working branch. Use clear commit messages. A separate issue is optional
   when the user's request already defines the task.
2. Inspect the diff, run checks appropriate to the change and record actual results.
   Routine work needs no independent reviewer, PR, G00–G08 milestone approval or
   F-series qualification. The coding agent may review its own routine changes.
3. Publish verified changes directly to `main` using an expected-head check and
   ordinary fast-forward updates only. Fetch current `main` immediately before
   publishing; if it moved, incorporate the current work and rerun affected checks.
   Never force-push, overwrite another contributor's work or bypass actual
   repository protections. Report a real permission/protection blocker if one occurs.
4. Open a PR **only when the owner explicitly asks to review the change in a PR**.
   Do not create PRs as an automatic delivery requirement. Do not automatically
   merge existing review-requested PRs under this routine-work policy.
5. Report what changed, the commit/branch or integrated revision, checks run and any
   remaining blocker. Do not equate a commit, integration or passing tests with a
   model-learning achievement.

Run local verification and the configured GitHub Actions checks when available.
Never claim hosted CI passed unless it actually executed successfully. Do not buy
CI or GPU capacity without authorization. The detailed workflow is [WORKFLOW.md](docs/engineering/WORKFLOW.md).

## One active student: V2

- Continue the existing project-owned V2 Transformer and Academy curriculum from
  the verified accepted V2 checkpoint. Issue #143 and ADR 0007 define the selected
  architecture; the later V2 ADRs document implemented continuation and Academy
  behavior. Do not restart development or create a replacement student.
- Preserve the frozen 4,096-token tokenizer, model architecture, accepted weights,
  checkpoint ancestry and backups. Never overwrite an accepted checkpoint or treat
  merging code as restoring trained weights. Material architecture changes need a
  documented rationale and explicit owner direction.
- Select bounded lessons from verified, authorized V2 TRAIN data. Use the existing
  new-lesson continuation path; exact same-run recovery and a new lesson are distinct
  operations. Declare optimizer handling and preserve the 15% previous-lesson
  rehearsal requirement. Do not silently reset neural weights.
- Evaluation must target the skill actually taught. Keep TRAIN, diagnostics and
  held-out examination data separate. Never use examination failures as corrective
  teaching data. Set learning/retention acceptance criteria before scoring a new
  candidate; preserve raw neural responses, real weight changes and measured costs.
- Preserve the accepted student when a candidate fails learning or retention checks.
  Do not claim understanding from training loss, memorized examples or a teacher
  reconstruction function. Inference must use Mentra's neural predictions, not
  hardcoded grammatical answers or another pretrained model answering for it.
- Removing routine workflow gates does not remove checkpoint validation, tests,
  data integrity, retention checks or evidence requirements for learning claims.
  Follow the user's current curriculum priorities; do not invent new qualification
  programs or run additional experiments merely to satisfy archived milestones.

### Permanent architecture rule — one learning system

- There is exactly one active V2 student, one frozen tokenizer, one production model parameterization, one ordered curriculum, one shared training engine and one accepted-checkpoint ledger.
- All lesson types, including six-phase reasoning and later QUEST/metacognition, must use the native document schema and training.language engine. Use tested objective/options inside that engine; do not create parallel reasoning/Academy trainers, checkpoint formats, model copies or a fallback lineage.
- training.continuation is the only new-lesson continuation boundary. training.language is the shared optimizer/training engine. mentra v2 recover resumes the exact same run; it is not a fallback path. mentra v2 review-candidate is the post-training acceptance operation.
- A failed candidate never causes a fresh production root. The accepted ledger remains unchanged and its existing checkpoint is the only parent for the next lesson. Keep failed candidate evidence for diagnosis; fix the actual cause within the same architecture.
- Lesson-specific objectives are permitted only as explicit, tested configurations of the shared trainer. The six-phase reasoning objective gives the six phase means equal weight per trajectory. Metacognition/QUEST is the next stage after reasoning.
- Smoke runs are disposable infrastructure checks and cannot become production parents. Historical research scripts are not alternative product pipelines. Do not run or recommend endless matched experiments when a current architecture decision has already been made.

## V1 archive boundary

V1, its F0–F4/F-series qualification program and its old G00–G08 delivery program
are historical reference only. **Do not add V1 features, F-series qualifications,
legacy model experiments or new V1 curriculum stages.** They are not prerequisites
or blockers for V2 development.

Leave existing V1 code, tests, accepted F1 records, research reports and archive
references intact. Existing legacy regression tests may still run to protect that
history; running them does not reopen V1 development. Do not move, delete or rewrite
historical evidence to make the active track look cleaner. Preserve documented
positive transfer findings and failed/inconclusive results with their original scope.
`research/INDEX.md` and the frozen archive remain the historical source of truth.

## Engineering and safety

- Source of truth for code: `src/mentra/`. Before source edits, read
  `architecture/modules.json` and `docs/architecture/MODULES.md`. Extend existing
  responsibilities; keep the 16-domain layout and maintained Python files below
  400 physical lines. No numbered, dated or task-named source modules.
- Test real native state when changing gradients, masking, replay, saving/loading
  or recovery. Run relevant regressions and the complete local suite for substantive
  integration changes; use proportionate checks for documentation-only work.
- Python 3.10+, typed boundaries, deterministic CPU checks, no import-time network
  or filesystem side effects, and clear failures. Distinguish CPU tests, skipped
  CUDA tests and actual GPU execution. Detection alone is not GPU verification.
- Use `torch.load(..., weights_only=True)`, strict schemas and verified SHA-256
  hashes for trusted checkpoints. Keep trained binaries outside Git.
- Keep credentials, private data, generated weights, notebook outputs and temporary
  artifacts out of commits. Verify data authorization and factual teacher content.
  Do not enable billing, paid jobs, public model release or private-data uploads
  without the owner's authorization.
- Never force-push, falsify measurements, rewrite past research verdicts or alter
  `archive/pre-rebuild-2026-11-12`. Keep changes focused and reversible.

## CogniGraph context rules (added by CogniGraph upgrade)

How to read what you see (applies to every injected briefing and tool result):
- Read the text word by word. Quote the exact line you rely on before you
  interpret it. A heading is not evidence; the lines under it are.
- Label every claim you use: STORED CLAIM (came from memory text) or
  SOURCE-VERIFIED (you opened the current file). Repetition does not promote
  one into the other.
- If two parts of a briefing disagree, quote both and name the conflict. Do not
  quietly pick the one that fits your plan.
- A count like `KNOWN (2 of 8)` means six lines were dropped. Say that the
  visible set is partial instead of treating it as the whole picture.
- "Verify against current source" is an instruction to verify, not boilerplate.
  A stale anchor warns that code moved; it does not prove a stored fact false.
- A digest is a front page over the verbatim briefing below it. Read both: the
  digest gives direction, the verbatim lines carry the evidence and IDs.

What CogniGraph is for:
- It is the project's PERSISTENT MEMORY across sessions: decisions, constraints,
  components, freshness warnings, goals and check state. Use it to keep track of
  the project, not as a checklist to satisfy.
- It is also YOUR memory of mistakes. When you get something wrong — a wrong
  flag, a stale fact you trusted, a test result you misread, a dead end — record
  it immediately as negative knowledge: `memory_checkpoint_task(failures=...)`,
  `memory_supersede` when you know the correction, `memory_flag_fact` when you
  only suspect it. Tag a standalone mistake fact `known-failure` so the
  guardrails lane and pre-coding briefing can surface it. That is how the next
  session starts less mistaken.
- Before a similar task, look for those failures and constraints first. An agent
  that re-derives the same dead end has not learned from its memory.
- "Evolving" means the corpus the next session reads gets better. It does NOT
  mean the model's weights train: `evidence_type='agent'` never trains ranking,
  and a green test alone is not proof that a fact helped.

