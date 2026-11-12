# Mentra Academy K0 — starter lesson data and exercise-based examinations

**Status (2026-11-12): candidate public developmental data and preregistration proposal.** This file does not establish model learning, an exam pass, a released dataset, or working integration with the maintained trainer. Related: [Academy contract](LEARNING_CONTRACT.md), [Issue #51](https://github.com/Orchard254/Mentra-Ai/issues/51). No neural training or hosted CI is authorized by this specification.

## Historical early-K0 exercise set — NOT the first lesson anymore

**Owner correction (2026-11-12):** The 255/120/120 public English-question JSONL examples were created with an unverified assumption that the randomly initialized student already understood instruction sentences, letter case and counting. They are useful as **later-stage research/development negatives**, but **must not** be run as the initial Academy lesson.

The enforceable prerequisite-first path is documented in [ADR 0005](../architecture/adr/0005-novice-pattern-prerequisites.md), [ADR 0006](../architecture/adr/0006-relational-foundations-before-language.md) and [lessons.json](../../datasets/academy/foundation/lessons.json): K0.P0 copying → K0.P1 SAME/DIFFERENT → K0.P2 ordered JOIN → K0.P3 REVERSE/REPEAT → K0.P4 symbolic relations → K0.A0 alphabet order → K0.A1 alphabet size 26 → K0.A2 uppercase/lowercase → K1 words. Later knowledge is never assumed; notation must itself be taught. The original 600-question K0 exam proposal must be **re-scoped and preregistered per stage** after those earlier requirements have implementations. It is not a current K0 promotion gate. Do not use these 495 rows as the first lesson or claim a new score based on them.

**Measured failure retained:** 600-step single-case experiment, 52 taught examples, 0/20 public diagnostic. A read-only probe answered "uppercase" for all 52 familiar questions (26 correct by constant response), failed all 20 validation and all 20 diagnostic. These failures prompted the new lesson order; they do not prove that the new approach has succeeded. The old academy-train path is research-only and fail-closed by default.

## The outcome we are teaching, not just measuring

- **K0:** demonstrate usable *written* English-alphabet knowledge in six separately graded families: letter at alphabet position, case identification, case conversion, relative alphabetical order, immediate predecessor/successor, and missing letter in ordered sequences. Phonics, handwriting, seeing pictures, meanings and word construction are NOT K0 achievements.
- **K1 (after verified K0):** reuse acquired symbol knowledge and learn ordered concatenation from varied examples (`m + a → ma`, `ma + ma → mama`, alternatives), then answer genuinely novel letter/syllable combinations. A correct demonstration example is not evidence of generalization.
- The primary learner is **one native student checkpoint lineage**; matched scratch baselines are temporary scientific controls, not the Academy's replacement architecture.

## Public starter records

The three `datasets/academy/k0/*.jsonl` files use one UTF-8 JSON record per exercise with: `id`, `lesson_id`, `skill_family`, `split`, `phase`, `prompt`, `expected_answer`, `teaching_hint`, `source`.

| Public file | Records | What it can be used for |
|---|---:|---|
| `teaching_examples.jsonl` | 255 | Worked examples, scaffolded practice and labeled training candidates |
| `diagnostic_examples.jsonl` | 120 | Development feedback and targeting remedial lessons; not an exam |
| `validation_examples.jsonl` | 120 | Development selection/checks under a preregistered policy; never serve as the sealed confirmation |
| **Private sealed examination (not committed)** | Proposed **100 per family = 600** | One-time promotion decision after training/configuration are frozen |

The records are **illustrative starter data**, not sufficient by themselves to claim an adequate teaching curriculum. Add verified variants, worked demonstrations, increasingly independent practice, changed question wording and difficulty before real training. Every record here is original deterministic project-generated text, with no externally scraped or model-generated material. Do not use this JSONL directly as the plain-text byte corpus: the present `load_corpus` accepts raw UTF-8 streams and trains next-byte prediction, not question/answer episodes. A bounded implementation PR must add a format-aware episode renderer and response-only objective policy; preserve independent read-only evaluation.

## Lesson procedure

1. Record the untrained model's per-family baseline on a designated development suite, source commit, initialization seed and hardware.
2. **Demonstrate:** present a few clear correct pairs and rule-oriented explanations for each family. A `worked` phase is not a claim that the model understood the explanation.
3. **Guide:** introduce incomplete tasks, corrections and hints; a trainer may use labeled correct target answers, but cannot silently alter the answer key.
4. **Practice:** remove hints and vary operand letters, question order, punctuation and context. Log mistakes by family.
5. **Diagnose/remediate:** score only the public diagnostic split during iteration. Produce additional independently checked examples for weak families; budget all steps and attempts. Avoid recycling the same exact correction endlessly.
6. **Freeze:** lock teaching generator, curriculum, model checkpoint, decoding policy, scoring rules, criteria and attempt count before examining the sealed confirmation suite.
7. **Examine:** a trusted independent evaluator instantiates a protected test generator/seed after the freeze, produces varied unseen prompts, and calls the *native* student directly with no teacher model, internet access, hints, reference answers or retrieval.
8. **Decide:** only accept and hash the student checkpoint if every preregistered competency family passes, with documented per-family failures and negative cases. Otherwise preserve the last accepted checkpoint and assign bounded remediation. For the first K0 no parent competency exists; for K1 onward retest all earlier accepted skills.

## Proposed independent exam contract (requires preregistration before first run)

- **Exam:** 100 independently generated questions per K0 skill family (600 total); stratify by letters/positions/case, yes/no balance where applicable, changed prompt format and length. The evaluator holds answer-generation code and a private sealed seed in an owner-authorized location and prevents access from training, prompting, diagnostics and hyperparameter tuning.
- **Threshold:** ≥95% *exact response accuracy separately for each of the six families*, not just pooled average. Also report the exact count correct and a baseline; this is a proposed threshold, **not an observed score**.
- **Formatting:** unambiguous prompts with `Answer:` prefix, exactly one requested output (a letter, `yes`/`no`, `uppercase`/`lowercase` as appropriate). Use deterministic greedy decoding, stop at the first newline/explicit terminator and fix maximum output length. `MentraLM.generate` currently samples via `torch.multinomial`; do not use stochastic generation to score a high-stakes exam.
- **Grading:** pure independent answer-function and strict type-aware equality. Whitespace trimming is permitted; case-sensitive checks for case-dependent answers. Missing, extra, echoed, multi-answer, or malformed outputs fail. There is **no external LLM-as-judge**, partial credit by impression, or training-loss-only pass.
- **Leakage:** public files may share the 26 *symbols* by necessity; test whether the learner applies knowledge under **new full prompts, letter combinations and held-out templates/seed families**. Do not incorrectly require that individual alphabet letters be unseen. Avoid identical normalized prompt-answer episodes across public splits, disallow exact leaked final prompts, and audit generator lineage. The finite alphabet means passing this suite proves a bounded written-symbol competency, not open-ended reasoning.
- **Independence:** the agent writing the teaching curriculum must not inspect, tune to, or reveal sealed exam answers. Independent reviewer checks count, data split, source/checkpoint hashes, output transcripts and per-family scores. New protected attempts need a preregistered protocol; do not adapt repeatedly to the same sealed test.
- **Negative controls:** untrained model should not unexpectedly pass; answer-echo, a constant-response model, memorized examples and deliberately corrupted model outputs must not pass; cross-split duplicate insertion and grader normalization errors must cause failures.

## Implementation status and remaining graduation gates

**Candidate implementation (feature PR; pending independently executed tests and review):** the Academy loader parses typed public exercises and checks explicit split/schema/duplicate boundaries; `mentra academy-train` trains the native K0 student from scratch on **answer-only** labels and saves an **unaccepted** candidate; `mentra academy-evaluate` uses deterministic greedy newline-terminated inference and exact correct/total counts by skill family on public diagnostic/validation questions. Ordinary `mentra train` and exact-data `--resume-from` remain unchanged. This is **not** evidence of successfully trained knowledge.

**Still missing:** independently witnessed local run with actual model performance and full commands/source SHA; verified teaching coverage and fair baseline controls; *separately held sealed K0 examination* and immutable accepted checkpoint promotion gate; verified K1 new-lesson continuation on that accepted K0 state, K0 retention and rollback policy. Neither public development accuracy nor lower teacher-forced response loss is a graduation result. G00 agent execution and main protection requirements remain open; exhausted GitHub Actions credits are not test success.
 

## Later K1 transfer and retention

After K0 passes, train **the same accepted student weights** on varied ordered-concatenation examples, not a newly initialized class model. Test unseen letter/syllable pairs, operand orders, lengths and changed prompts; re-examine all six K0 families pre/post. Report K1 target-acquisition examples/steps, **K0 + K1 all-in** training/teaching/evaluation/time cost, K0 retention and any rollback. If a matched scratch or irrelevant-pretraining control differs, do not call that proof of superior learning without equalizing budgets, verifying transfer and reproducing under independent seeds.

**Next implementation task:** bounded G01/Issue #51 agent PR for a checked K0 lesson generator, episode renderer, deterministic exercise examiner, leakage/negative-control tests and trustworthy local CPU evidence. This starter data branch should be reviewed without conflating documentation/sample rows with demonstrated student capability.
