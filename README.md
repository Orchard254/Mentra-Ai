# Mentra AI

**An original neural student educated continuously through a Kenya-inspired curriculum: teach one lesson, examine mastery, preserve prior knowledge, then advance using the same evolving weights.**

Mentra is **not** a wrapper around an existing pretrained model. We train the project's own neural weights from a documented initialization; outside LLMs may later provide independently checked lessons, but must never be silently substituted for the student.

**Owner-defined training mission:** [MENTRA ACADEMY — binding learning contract](docs/product/LEARNING_CONTRACT.md). Training material follows the binding sequence (**F0 readiness diagnostic → F1 input-dependent learning → F2 copying → F3 formal relationships → F4 transformations → K0 alphabet → K1 blending → K2 semantic relations → original compositions**), with independently withheld exams, accepted checkpoint lineage and previous-skill retention. F0 is engineering evidence, not Academy promotion. **This learning pathway is a product requirement, not an optional research test.**

**Reality check:** This is a *clean, working engineering foundation*, not an intelligent general-purpose model or a proven data-efficient learning breakthrough. The initial learner is the original small causal Transformer with a UTF-8 byte tokenizer. Every scientific claim needs held-out evaluation and matched baselines.

## What makes Mentra Academy's teaching method different

Many language models are initially trained by predicting tokens from large, mixed text corpora and may later receive instruction tuning or preference/reward-based training. **Mentra's intended primary learning pathway is not an indiscriminate corpus-first prerequisite to its first lesson.** Start with independently verified, prerequisite-based education of one persistent student, then assess whether earlier knowledge helps it learn later operations and concepts.

**Two distinct roles for examples:** `m + a → ma`, then `ma + ma → mama` *illustrate reuse* of previously known symbols, a composed unit and the combination operation. **Varied demonstrations** such as `d + a → da`, `b + o → bo` and `k + i → ki` are intended to *teach the general combination rule*. Only successful unfamiliar, independently held-out combinations demonstrate the model learned to apply that rule; reproducing the taught examples alone does not.

At each lesson, measure **new acquisition, rule generalization, how prior mastery affects next-skill learning, and earlier-skill retention**. Temporary scratch/control students may test causal transfer, but the product is one continuing neural lineage. This difference is primarily in **lesson organization, progression and verification**; it does **not** assert that Transformers, backpropagation, next-token loss or existing LLM research cannot support curricula. Larger licensed language corpora can supplement later competencies, not displace the F1–F4 and K0/K1 prerequisites.

See [the binding Academy contract](docs/product/LEARNING_CONTRACT.md) for exact teaching, transfer and examination requirements.

## Experimental K0 classroom training (not graduation)

This implementation stage teaches the **native** student using K0 question/answer exercise pairs, rather than feeding JSONL as a raw next-byte corpus. The answer-only objective masks question and hint tokens from the training loss. It writes a **candidate checkpoint**, not an accepted student or a passed kindergarten exam.

```bash
mentra academy-train --research-only \
  --train-exercises datasets/academy/k0/teaching_examples.jsonl \
  --val-exercises datasets/academy/k0/validation_examples.jsonl \
  --output-dir output/academy-k0 --max-steps 100
mentra academy-evaluate \
  --checkpoint output/academy-k0/candidate.pt \
  --exercises datasets/academy/k0/diagnostic_examples.jsonl \
  --split diagnostic
```

For Windows PowerShell, enter each command on one line or replace backslash continuations with backticks. Both commands are **development-only**: K0 has not passed a protected blind examination. Do not use the public validation split for final graduation. K1 cannot yet continue the same accepted checkpoint under a verified retention gate. Legacy `mentra train --resume-from` still enforces exact same-data recovery and is unchanged.

## Permanent module ownership for AI agents

**16 subsystem boundaries exist: 9 original active domains, 1 active read-side M001 memory prototype and 6 reserved domains.** M001 memory is **not** native neural continual learning or confirmed understanding. The [machine-readable domain registry](architecture/modules.json), [module map](docs/architecture/MODULES.md), and [architecture decision](docs/architecture/adr/0003-subsystem-contracts.md) specify every stable folder, canonical first file and individual test path. The tests reject unregistered flat code, numbered/temporary modules and missing tests when a mechanism is activated. We intentionally do **not** create empty Python placeholders for hypothetical features. The external commands `mentra doctor|train|generate|inspect|evaluate` stay unchanged.

**How the second pass works:** first-pass temporary note tokens are compared for recurrence. A shared note token attracts attention; the system then revisits exact source spans to determine a *possible* reason. No overlapping temporary tokens means no R2 candidate, even when the sentences might mean the same thing. The current result is **34 passing isolated tests**; [read the limitations](research/m001-reading-validation/R2_REPORT.md).

## Native neural learning from reading observations (M001-R3, research-only)

The earlier M001 reader and relationship checks are **programmed**. R3 provides a separate opt-in path to train real native model weights from observed words in local chapters, with strict source-level validation splits:

```powershell
mentra reading-train --db output/reading.sqlite --train-sources chapter-1 chapter-2 --val-sources chapter-3 --output-dir output/reading-research --research-only --steps 120
```

The current small scratch trial: 2/2 seeds update native weights and complete familiar withheld templates 20/20; **simple character-ngram retrieval also gets 20/20, and on changed wording the native models get 0/12 versus lexical 12/12**. Swapping familiar temporary notes has no effect. Therefore this demonstrates **limited statistical learning, NOT learned reading comprehension, semantic relationships or useful neural working memory**. The accepted F1 checkpoint was not accessed; F2 is not graduated. [Full R3 results](research/m001-reading-validation/R3_REPORT.md) and [ADR 0009](docs/architecture/adr/0009-native-reading-rehearsal.md).

## Read, compare, and explain provisional patterns (M001-R2, draft)

After `mentra read` or `mentra study-reading`, use:

```powershell
mentra compare-reading --db output/reading.sqlite --limit 20
mentra compare-reading --db output/reading.sqlite --source chapter-one
mentra study-reading --file chapter.txt --source chapter-one --question "Does cow eat grass?" --review --compare
```

The optional second pass compares observations **already in memory** and returns their original source IDs, exact spans, and explicit reasons a pair may share a pattern. It separates repeated source claims, contradictions, reversed participant roles, shared relations and mere word overlap. **Every result remains provisional.** This is a programmed, limited grammar/lexical baseline; no neurons or accepted native weights are merged or updated. It does not decide which contradictory source is correct. If more than 250 observations are selected, narrow the comparison with `--source`. [R2 evidence](research/m001-reading-validation/R2_REPORT.md) and [ADR 0008](docs/architecture/adr/0008-second-pass-pattern-rationale.md).

## M001 prototype: active reading and source-evidence retrieval (draft)

M001 R0 stores passages, temporary compact notes, provisional shared-word patterns and explicit review steps in a local SQLite file. M001 R1 adds **source-limited** evidence retrieval, not automatic reasoning. These are programmed methods, **not** a learned neural language understanding system and **not** accepted Academy checkpoint training.

Run an end-to-end cycle on your own UTF-8 text file:

```bash
mentra study-reading --file chapter.txt --source chapter-one --purpose "read and recall" --question "Does cow eat grass?" --review --db output/reading.sqlite
mentra ask-reading --question "Is goat an animal?" --db output/reading.sqlite
```

The first command keeps the **closed-book recall** separate from an explicitly requested source reread and the open-book cited answer. The second can check multiple stored sources and will abstain on unfamiliar grammar or conflicts. A positive result means **the source asserts this**, not that an external fact has been verified. All surface-pattern links remain provisional. No external APIs, network calls or modifications to the accepted native student occur. Review [M001-R1 report](research/m001-reading-validation/R1_REPORT.md) and [ADR 0007](docs/architecture/adr/0007-reading-evidence.md) before using this prototype for decisions.

## M001 prototype: active reading (research-only, not Academy promotion)\n\nA local source-backed observation reader has been added on a draft branch. It records short temporary notes, compares provisional overlap patterns, and performs explicit source-review gap correction. Closed-book recall accesses only compact notes, and every pattern remains **unverified**. Commands: `mentra read --file <local.txt> --source <id>`, `mentra recall --source <id>`, `mentra review-reading --source <id>`, `mentra reading-patterns --source <id>`, `mentra inspect-reading --id <n>`; use `--db <local.sqlite>` if needed. This component neither reads unrestricted semantics nor updates the accepted native student. See `research/m001-reading-validation/REPORT.md`.\n\n## Start here (agent or engineer)

Requirements: Python 3.10+, PyTorch. GPU optional. No API key is needed.

```bash
python -m pip install -e ".[dev]"
mentra doctor
pytest -q
mentra train --train-file datasets/examples/train.txt --val-file datasets/examples/val.txt \
  --output-dir output/first-run --max-steps 20 --eval-every 5 --context-size 32
mentra generate --checkpoint output/first-run/best.pt --prompt "The farmer" --max-new-tokens 30
mentra inspect --checkpoint output/first-run/latest.pt
```

Windows PowerShell: run the same commands on separate lines (or use backticks for continuation). The example corpus is an **infrastructure smoke test**, not training data suitable for a useful language model.

Resume **exactly the saved training process** (recovery, **not the new-lesson continual-learning operation**):

```bash
mentra train --train-file datasets/examples/train.txt --val-file datasets/examples/val.txt \
  --output-dir output/first-run --max-steps 40 --eval-every 5 --context-size 32 \
  --resume-from output/first-run/latest.pt
```

**Important known gap:** Today's `--resume-from` rejects changed lesson data. It cannot yet advance from K0 to K1 using the same weights. Implement and verify a separate sequential-lesson continuation path under [G01.2](agents/program.json) rather than removing exact-resume integrity checks. Do not report Mentra as an operational continual learner until that is proven.

The trainer rejects changed data, model dimensions, and optimization settings when resuming; creates versioned, safe-loading PyTorch state; and records deterministic train/validation provenance. It does **not** silently open a final test split. GPU bit-exactness across hardware/library versions is not guaranteed.

## Where to work

| Location | Responsibility |
|---|---|
| `src/mentra/` | Maintained student neural architecture, data, training, checkpoint, inference, CLI |
| `tests/` | Unit, safety, and end-to-end regression tests; deterministic CPU smoke |
| `datasets/examples/` | Tiny, explicit train/validation smoke fixtures only |
| `docs/product/` | Owner-confirmed product vision and capability requirements |
| `docs/architecture/` | Design and immutable architectural decision records |
| `docs/engineering/` | Agent workflow, release and quality standards |
| `docs/operations/` | Checkpoint, security, cost and operational policies |
| `research/` | Indexed historical findings and immutable archive pointers |
| `agents/tasks/` | Small, testable AI-agent task contracts and sequencing |
| `.github/` | PR/issue templates, code quality and CI |

## Authoritative project context

1. [Mentra Academy learning contract](docs/product/LEARNING_CONTRACT.md) — **authoritative mission, curriculum, exams and evidence expectations**.
2. [AI agent instructions](AGENTS.md) — **mandatory for autonomous coding agents**.
3. [Product vision](docs/product/VISION.md) — what Mentra is meant to become.
4. [Architecture](docs/architecture/OVERVIEW.md) and [ADRs](docs/architecture/adr/).
5. [Engineering rules](docs/engineering/WORKFLOW.md) — what counts as a finished change.
6. [Research evidence index](research/INDEX.md) — prior successes, negative results and archive provenance.
7. [Current task](agents/tasks/NEXT.md) — the next capability increment; not another version-number experiment.

## Earlier Mentra discoveries

The historical studies contain positive **scoped skill-transfer/target-acquisition speedups**, successful reductions in some verifier-query costs, and serious shared-weight retention failures. In V0.46-a2, the six completed mixed-pretraining comparisons acquired the target faster than scratch, but four runs were incomplete and total pretraining exposure was much higher; no general *total-cost* improvement was certified. In V0.45, pretraining was slower on ten paired seeds. Both belong in the learning plan: preserve successful mechanisms, measure all costs, and solve forgetting incrementally. [Evidence and exact archive reports](research/INDEX.md).

## Archive and model weights

The **pre-rebuild repository** is preserved at commit [`606169f`](https://github.com/Orchard254/Mentra-Ai/tree/606169f40461ac0fc3e27b7f38beade5edcd1df1), with the convenience branch [`archive/pre-rebuild-2026-11-12`](https://github.com/Orchard254/Mentra-Ai/tree/archive/pre-rebuild-2026-11-12). It includes the historical Python modules, protocols and benchmark evidence. These are **not** deleted from Git history. Historical checkpoint binaries are **not** included in that Git revision and require separately hash-verified restoration; see [checkpoint policy](docs/operations/CHECKPOINTS.md).

No one needs to manually write project code: agents should implement and validate changes in branches, then merge after checking safety and evidence. The owner supplies external access (for example, Colab sessions or API credentials) and approves paid computing, but should not be asked to modify source files.

## Foundation-first curriculum (owner-approved; development evidence only)

`mentra foundation-train --output-dir output/foundations --max-steps 1200`
implements bounded CPU checks followed by copying and equality lessons. It loads
previous development-passing weights, explicitly resets the optimizer, uses 25%
prior labeled practice after the first lesson, and stops on failed task/retention
gates. See `agents/tasks/FOUNDATIONS.md` and ADR 0005 for the frozen protocol.
This development path and PR #74's readiness diagnostic precede K0. The agreed
order is F0 → F1 → F2 → F3 → F4 → K0 → K1 → K2. F0 certifies no Academy
skill; development COPY/SAME scores do not independently qualify F2/F3.
The K0→K1 API and Academy promotions still require verified implementation.
All existing foundation checkpoints remain candidates.

## Reliability guardrails

Legacy English K0 training now requires explicit `--research-only`, including the
Python API (`AcademyTrainOptions(research_only=True)`). Normal Academy advancement
is blocked until independently accepted prerequisite evidence and continuation
are implemented. Research candidates cannot graduate a lesson. Low-level corpus
`train` remains an infrastructure/research interface, not an Academy promotion.

Foundation selection ranks the weakest required class, retained skill and SAME
negative-position group, then uses public validation answer loss as tie-breaker.
Missing required position coverage fails closed. Selection ranking and threshold
qualification are separate. New source changes do not alter historical verdicts.
See research/reliability/REVIEW.md for restored-checkpoint verification, prepared
fresh public data and remaining independent/multi-seed qualification work.

Selective position checks also require off-target-positive and distractor-negative contexts. Incomplete validation coverage is rejected before training; old POS templates alone cannot qualify selective comparison.
