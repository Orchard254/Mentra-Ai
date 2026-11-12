# Mentra Academy K0 — starter lesson data and exercise-based examinations

**Status (2026-11-12): candidate public developmental data and preregistration proposal.** This file does not establish model learning, an exam pass, a released dataset, or working integration with the maintained trainer. Related: [Academy contract](LEARNING_CONTRACT.md), [Issue #51](https://github.com/Orchard254/Mentra-Ai/issues/51). No neural training or hosted CI is authorized by this specification.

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
 

## Controlled K0 one-competency recovery experiment (proposed)

The 2026-11-12 development candidate with 132,864 parameters, 400 optimizer steps and 3,200 presentations scored 5/120 (4.17%) public diagnostic questions. A subsequent 36-answer inspection (12 taught with hints, 12 taught without hints and 12 diagnostic) showed only 1/12 correct under each condition, while all 36 responses terminated correctly. Model outputs collapsed mainly to a few recurring strings. This supports **a learning/conditioning failure in this experiment**, not the hypothesis that failure is primarily caused by answer format or unseen question wording.

Instead of immediately scaling model size or taking a protected exam, test **one bounded skill at a time** with the same original neural student architecture. The exploratory `--skill-family case_identification` option filters the training and public validation examples to just uppercase/lowercase identification (52 training records, 20 validation). New training uses `--hint-policy none` by default, so development training/inference question framing matches. `--hint-policy phased` remains an explicit comparison arm. Checkpoints explicitly record the skill scope and hint policy. **Full** selected public validation exercises are used to choose the lowest-loss candidate instead of the first 24 rows.

Experiment sequence: (a) establish random/untrained response baseline and fixed seed; (b) teach just case identification, measuring familiar and public diagnostic accuracy separately; (c) compare hint/no-hint policy under matched steps, model size and seed; (d) only after reproducible familiar performance attempt changed-question diagnostic transfer. Consider adding more verified examples/structured scaffolding before changing architecture. A success confined to one family is **not K0 graduation**. Do not advance to K1 without all six independently protected mastery gates and retention plan.

Example (Windows PowerShell; each command on one line):

```powershell
py -m mentra academy-train --train-exercises datasets/academy/k0/teaching_examples.jsonl --val-exercises datasets/academy/k0/validation_examples.jsonl --output-dir output/k0-case-first --skill-family case_identification --hint-policy none --max-steps 600 --eval-every 50 --batch-size 8 --d-model 64 --n-layers 2 --n-heads 4 --context-size 256 --device cpu
py -m mentra academy-evaluate --checkpoint output/k0-case-first/candidate.pt --exercises datasets/academy/k0/diagnostic_examples.jsonl --split diagnostic
```

### Read-only probe after the first single-skill run

The owner-supplied first isolated `case_identification` run (2026-11-12, 132,864 parameters, 600 steps, seed 42) achieved **0/20 public diagnostic answers**, despite a best teacher-forced development loss of **0.5603** at step 400 and a final-step training answer loss of **0.0623**. Both numbers are valid observations but neither measures independent exact-answer competence. The answer strings `uppercase` and `lowercase` share a long suffix, so teacher-forced byte loss may look favorable even when the decisive first token is not chosen correctly. Confirm rather than assume this explanation.

The experimental **read-only** `mentra academy-probe` command takes the existing `candidate.pt` and emits the actual answers, completion status, counts per repeated response, and comparisons to the published public answer keys. Probe training, validation and diagnostic splits **separately**, with no hints, optimizer steps or protected exam access. It checks source-hash provenance for the published training/validation files.

```powershell
py -m mentra academy-probe --checkpoint "output\k0-case-20261112-103350\candidate.pt" --exercises datasets/academy/k0/teaching_examples.jsonl --split train
py -m mentra academy-probe --checkpoint "output\k0-case-20261112-103350\candidate.pt" --exercises datasets/academy/k0/validation_examples.jsonl --split validation
py -m mentra academy-probe --checkpoint "output\k0-case-20261112-103350\candidate.pt" --exercises datasets/academy/k0/diagnostic_examples.jsonl --split diagnostic
```

**Diagnostic branching:** high familiar accuracy but low validation/diagnostic suggests weak transfer across wording/templates. Low accuracy on familiar examples suggests a more basic conditioning/objective/training issue. High teacher-forced loss improvement with poor free-running exact accuracy suggests a response-generation or metric-selection mismatch. This probe is for diagnosis only; do not use its public answers for protected promotion.
 
## Later K1 transfer and retention

After K0 passes, train **the same accepted student weights** on varied ordered-concatenation examples, not a newly initialized class model. Test unseen letter/syllable pairs, operand orders, lengths and changed prompts; re-examine all six K0 families pre/post. Report K1 target-acquisition examples/steps, **K0 + K1 all-in** training/teaching/evaluation/time cost, K0 retention and any rollback. If a matched scratch or irrelevant-pretraining control differs, do not call that proof of superior learning without equalizing budgets, verifying transfer and reproducing under independent seeds.

**Next implementation task:** bounded G01/Issue #51 agent PR for a checked K0 lesson generator, episode renderer, deterministic exercise examiner, leakage/negative-control tests and trustworthy local CPU evidence. This starter data branch should be reviewed without conflating documentation/sample rows with demonstrated student capability.
