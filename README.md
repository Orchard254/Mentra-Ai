# Mentra AI

## Active track: V2

**Owner decision, 2026-11-15:** V2 is the sole active student and development track.
Continue its accepted Transformer checkpoint, frozen 4,096-token tokenizer and
existing Academy curriculum. V1 is archived: its code, tests, F1 acceptance and
research evidence remain intact, with no further V1 features or F-series qualification.
The older V1 sections below are historical reference, not V2 prerequisites.

Routine work uses direct commits on a working branch and verified fast-forward
integration. PRs are only for changes the owner asks to review; no routine independent
reviewer or G00–G08 approval is required. See [AGENTS.md](AGENTS.md) and the
[current workflow](docs/engineering/WORKFLOW.md). This process change does not
promote a model, change accepted weights or remove learning/retention checks.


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

**16 subsystem boundaries are now reserved; 9 are implemented, 7 are future work.** The [machine-readable domain registry](architecture/modules.json), [module map](docs/architecture/MODULES.md), and [architecture decision](docs/architecture/adr/0003-subsystem-contracts.md) specify every stable folder, canonical first file and individual test path. The tests reject unregistered flat code, numbered/temporary modules and missing tests when a mechanism is activated. We intentionally do **not** create empty Python placeholders for hypothetical features. The external commands `mentra doctor|train|generate|inspect|evaluate` stay unchanged.

## Start here (agent or engineer)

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

## Staged training quickstart

The `staged-training` branch adds an explicit `--experiment` mode. Existing V2
training stays locked by default. Experiment mode records custom model/optimizer,
batch size, gradient accumulation, seed, device, precision and runtime settings in
each checkpoint. It has no default time cap; `--max-runtime SECONDS` is optional.
CPU uses FP32; optional `--precision bf16` or `fp16` requires a compatible CUDA GPU.
Experimental run files never replace the project's accepted student or tokenizer.

```bash
python -m pip install -e '.[dev]'
mentra v2 fit-tokenizer --corpus datasets/language/authored.jsonl --output runs/options-tokenizer.json --vocab-size 270
mentra v2 train --experiment --corpus datasets/language/authored.jsonl --tokenizer runs/options-tokenizer.json --output runs/options-demo --steps 2 --length 16 --n-layers 1 --d-model 32 --n-heads 4 --intermediate 64 --context-size 32 --vocab-size 270 --learning-rate .001 --betas .8 .9 --weight-decay .01 --batch-size 2 --gradient-accumulation 2 --seed 7
```

`curriculum.json` is a four-stage example. Stage names are arbitrary and order is
strict: replay and retention references must point to earlier entries. Each stage
uses either `steps` or `epochs`, explicit replay settings, one held-out loss or
perplexity target, optional earlier-stage regression limits, optimizer reset and
learning-rate scale. The packaged default names keep existing V2 commands compatible.

```bash
mentra v2 validate-curriculum --curriculum curriculum.json
```

Put JSONL files containing `{"text":"..."}` or plain UTF-8 `.txt` documents in
`data/<stage>/`, and point each stage's `data_paths` there. Splits are deterministic
by document (default 10% held out). Exact duplicates are counted and removed within
a stage; any TRAIN/held-out overlap across stages blocks training. Tokenizer fitting
uses TRAIN only, freezes its hash, and stops at the actual observed vocabulary when
the requested number of BPE merges cannot be learned. Small-data warnings use a
rough token budget, not a claim that the data will produce a capable model.

```bash
mentra v2 check-data --curriculum curriculum.json
mentra v2 fit-tokenizer --curriculum curriculum.json --out runs/my-run
```

Run stages in the configured order. Each successful stage creates an immutable
`stage-<name>.pt`; a failed loss/retention check stops training and saves a separate
`rejected-<name>.pt`. `initial.pt` is the last-good fallback before the first pass.
Replay fractions count supervised token labels; partial epochs mask unused labels.
Checkpointing occurs at optimizer boundaries (default every 10 steps). Exact
recovery requires unchanged data, config, implementation, seed and hardware/runtime.
A new continuation can move devices; its lineage records the parent file hash.

```bash
mentra v2 run-curriculum --curriculum curriculum.json --out runs/my-run
mentra v2 run-curriculum --curriculum curriculum.json --out runs/my-run --resume
mentra v2 run-curriculum --curriculum curriculum.json --out runs/first --stop-after-stage letters
mentra v2 run-curriculum --curriculum curriculum.json --out runs/later --from-checkpoint runs/first/stage-letters.pt
```

Every stage writes `metrics.jsonl`, `samples.json` (raw continuations and token IDs),
`retention.json`, `summary.json` and `report.md` into the run folder. Reports include
per-stage loss, perplexity, replay labels, earlier-stage before/after loss, runtime
and device. Configure `sample_prompts` and `generation_tokens` in the curriculum.
Optional `probes/<stage>.jsonl` files contain `{"prompt":"...","expected":"..."}`;
these are evaluated only, with exact text matching including whitespace. Override
paths with a `probes` mapping in the curriculum. Probe hashes are frozen for recovery.
Neither low loss nor passing these configurable checks certifies general understanding.

Baselines share the seed, frozen tokenizer, stage learning-rate schedule and total
supervised-label budget. `shuffled` samples all stages' TRAIN tokens from the start
and has no extra replay; `scratch-per-stage` resets weights and optimizer to the
same seeded initialization at every stage, then uses that stage's replay settings.
All modes stop on a failed check. Compare warns when stops or differing configs make
budgets unequal. Matching labels does not match FLOPs: replay can require additional
forward passes, so input-token counts and wall times are shown too.

```bash
mentra v2 run-curriculum --curriculum curriculum.json --out runs/shuffled --mode shuffled
mentra v2 run-curriculum --curriculum curriculum.json --out runs/scratch --mode scratch-per-stage
mentra v2 compare runs/my-run runs/shuffled runs/scratch
# Multiple model seeds; the document split seed stays fixed in curriculum.json.
# Custom seeds require explicit experiment: true in that configuration.
mentra v2 run-curriculum --curriculum curriculum.json --out runs/seeds --seeds 42 43 44
mentra v2 compare runs/seeds runs/shuffled
```
