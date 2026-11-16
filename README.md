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
  --train-exercises tests/fixtures/legacy/academy/k0/teaching_examples.jsonl \
  --val-exercises tests/fixtures/legacy/academy/k0/validation_examples.jsonl \
  --output-dir output/academy-k0 --max-steps 100
mentra academy-evaluate \
  --checkpoint output/academy-k0/candidate.pt \
  --exercises tests/fixtures/legacy/academy/k0/diagnostic_examples.jsonl \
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
mentra train --train-file tests/fixtures/legacy/examples/train.txt --val-file tests/fixtures/legacy/examples/val.txt \
  --output-dir output/first-run --max-steps 20 --eval-every 5 --context-size 32
mentra generate --checkpoint output/first-run/best.pt --prompt "The farmer" --max-new-tokens 30
mentra inspect --checkpoint output/first-run/latest.pt
```

Windows PowerShell: run the same commands on separate lines (or use backticks for continuation). The example corpus is an **infrastructure smoke test**, not training data suitable for a useful language model.

Resume **exactly the saved training process** (recovery, **not the new-lesson continual-learning operation**):

```bash
mentra train --train-file tests/fixtures/legacy/examples/train.txt --val-file tests/fixtures/legacy/examples/val.txt \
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
| `tests/fixtures/legacy/examples/` | Tiny, explicit train/validation smoke fixtures only |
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

The active V2 materials path starts with **same and different** (`F3-01` in the
Academy inventory). Copying/text-reproduction cards (`F2-01` through `F2-04`) are
optional practice, not required foundations or prerequisites for required lessons.
`scope.json` in `data/curricula/academy_materials_v1/` records the active
`required_lesson_order`: 49 required competencies plus four preserved optional
copying cards. These are V2 material IDs, not a revival of V1 qualification.
This selection changes no student weights and does not enable training.
Same/different practice includes letters and whole-number numerals (including zero
and multi-digit items). Numeric examples assess written numeral identity, not
counting, magnitude, arithmetic or equivalence between alternative notations.

**Data location policy (2026-11-15):** `data/curricula/` is the single source of truth for V2 teaching materials and native training corpora. `tests/fixtures/legacy/` stores historical Academy exercises, public remediation evidence, and disposable V2 test corpora, not approved production training data. The former top-level `datasets/` was retired. Historical evidence from earlier Git revisions retains its original paths. V1 student code and lesson code are unchanged.



V2 staged training is isolated from accepted project weights. Existing V2 defaults
remain locked; custom optimizer, seed, model, device or precision settings require
`"experiment": true` in the curriculum (or `v2 train --experiment`). That mode has
no default time cap; set `training.max_runtime_seconds` to bound it.
The limit covers the training loop of one invocation across checkpoints and stages;
`--resume` receives a fresh time allowance. A limit is checked after each update,
and a completed stage is evaluated and saved before pausing.
Every setting and the frozen tokenizer hash are stored in native checkpoints. CPU uses FP32;
optional GPU `bf16`/`fp16` autocast requires compatible CUDA hardware.

Install and run the complete CPU demo (three stages, 96 documents each):

```bash
python -m venv .venv
# Linux/macOS; on Windows use .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/make_demo_data.py
mentra v2 check-data --curriculum curriculum.demo.json
mentra v2 fit-tokenizer --curriculum curriculum.demo.json --out runs/demo
mentra v2 run-curriculum --curriculum curriculum.demo.json --out runs/demo --device cpu
mentra v2 run-curriculum --curriculum curriculum.demo.json --out runs/demo-shuffled --mode shuffled --device cpu
mentra v2 compare runs/demo runs/demo-shuffled
pytest -q
```

Read `runs/demo/report.md`. It contains stage loss and retention; `samples.json`
contains unedited generations and token IDs. Demo thresholds are deliberately
permissive so the plumbing runs; passing them is not evidence of language mastery.
Use a new output folder for another run, or `--resume` to continue the same run.

For your own data, put UTF-8 files in `data/<stage>/`: JSONL lines containing
`{"text":"..."}`, or plain `.txt` with one document per file. No metadata is
required. Edit the four-stage example `curriculum.json`: names are arbitrary
(e.g. `pp1`, `grade1`), and `data_paths` resolve relative to that JSON file.

```bash
mentra v2 validate-curriculum --curriculum curriculum.json
mentra v2 check-data --curriculum curriculum.json
mentra v2 fit-tokenizer --curriculum curriculum.json --out runs/my-run
mentra v2 run-curriculum --curriculum curriculum.json --out runs/my-run
```

Each stage needs `name`, `data_paths`, `steps` OR `epochs`, `replay_fraction`,
`replay_from`, `optimizer_reset`, `learning_rate_scale`, and a `gate` with either
`max_heldout_loss` or `target_perplexity`. The optional
`max_retention_regression` is a loss increase relative to immediately before the
stage: a number for all earlier stages, or a mapping of earlier-stage names to limits.
Set meaningful thresholds before running your data. Names, replay and retention
references must follow listed order. `steps` count optimizer updates; `epochs`
count TRAIN token-budget equivalents including replay, using sampled packed windows.
They do not guarantee each document is visited exactly once. Replay fractions count
supervised labels cumulatively, including partial updates; unused targets use PAD
masking. Multiple documents are packed with EOS separators into full contexts.

Splits are by whole document (default 10% held out, deterministic `split_seed`).
Exact within-stage duplicates are counted and removed; cross-stage TRAIN/held-out
leakage blocks training. Tokenizer fitting uses TRAIN from all stages, never held-out
text. It freezes its hash and stops when observed BPE merges run out, allowing a
smaller vocabulary without invented merges. `check-data` prints counts and rough
small-data warnings. Exact hashes do not catch paraphrases or shared source families.
The experimental tokenizer is separate from the accepted project's frozen tokenizer.

`model` accepts `n_layers`, `d_model`, `n_heads`, `intermediate`, `context_size`, and
`vocab_size`. `training` accepts `learning_rate`, `betas`, `weight_decay`,
`batch_size`, `gradient_accumulation`, `sequence_length`, `seed`, `device`,
`precision`, `max_runtime_seconds`, `epsilon`, `clip_norm`, `warmup_fraction` and
`final_lr_ratio`. Tokenizer size is `tokenizer.vocab_size` (at least 260, no larger
than model vocabulary). The model remains Mentra's V2 Transformer; architecture
settings change its size. Default target and smoke profiles keep their fixed shapes.

Each passing stage saves immutable `stage-<name>.pt`. Failure stops every mode and
keeps `rejected-<name>.pt` separately; `initial.pt` is the fallback before a first
pass. These are run-local decisions and never promote to the project's accepted
student. Recovery snapshots include optimizer/scaler, RNG, execution identity,
source hashes and progress; progress files publish only after durable checkpoint
bytes. Default checkpoint interval is ten updates (`checkpoint_every`). A crash can
repeat work since the last snapshot, never lose the previous accepted stage.

```bash
mentra v2 run-curriculum --curriculum curriculum.json --out runs/my-run --resume
mentra v2 run-curriculum --curriculum curriculum.json --out runs/first --stop-after-stage letters
mentra v2 run-curriculum --curriculum curriculum.json --out runs/later --from-checkpoint runs/first/stage-letters.pt
# Optional controlled interruption inside a stage, then use --resume:
mentra v2 run-curriculum --curriculum curriculum.json --out runs/paused --stop-after-steps 5
```

Exact recovery requires unchanged data, probes, config, implementation, seed and
hardware/runtime; pass the same CLI seed/device overrides again. A separate
`--from-checkpoint` continuation can move devices. For a saved stage it starts the
next named stage; for an original native V2 checkpoint it starts the first. Shapes
and frozen tokenizer must match. `optimizer_reset: false` preserves optimizer and
sampler state for native parents; `true` resets optimizer while keeping weights.
Never point a fresh experimental run at accepted artifacts as output.

Every stage writes `metrics.jsonl` (training curves and held-out measurements),
`samples.json`, `retention.json`, `summary.json`, and `report.md`. Configure fixed
`sample_prompts` and `generation_tokens`. Optional `probes/<stage>.jsonl` files
contain `{"prompt":"...","expected":"..."}`. Override paths using a `probes`
mapping in the curriculum. Probes are evaluation-only and scored by exact text,
including whitespace. Responses and token IDs are preserved. Public held-out loss
and probes are measurements, not proof of understanding.

Baselines use the same seed, frozen tokenizer, learning-rate schedule and planned
supervised-label budget. `shuffled` samples all stages' TRAIN data from the start
without additional replay. `scratch-per-stage` resets weights and optimizer to the
same seeded initialization each stage, then uses that stage's replay configuration.
All modes stop on failed checks; `compare` warns about incomplete or unequal budgets.
Matching labels does not match FLOPs: input-token counts and elapsed times are also
reported. Multi-seed comparisons keep each seed visible rather than hiding variation.

```bash
mentra v2 run-curriculum --curriculum curriculum.demo.json --out runs/demo-scratch --mode scratch-per-stage
mentra v2 run-curriculum --curriculum curriculum.demo.json --out runs/seeds --seeds 42 43 44
mentra v2 compare runs/demo runs/demo-shuffled runs/demo-scratch runs/seeds
```

For Google Colab, select a GPU runtime and use these cells. Keep the data and output
on Drive for persistence. CUDA detection alone does not verify execution: the run
records actual model/input device, precision, time and peak GPU allocation. This
branch's CPU tests have run locally; GPU tests require actual GPU hardware.

```python
from google.colab import drive
from pathlib import Path
import subprocess
import torch

drive.mount('/content/drive')
subprocess.run(['git', 'clone', '--branch', 'staged-training',
                'https://github.com/Orchard254/Mentra-Ai.git', '/content/Mentra-Ai'], check=True)
subprocess.run(['python', '-m', 'pip', 'install', '-e', '/content/Mentra-Ai[dev]'], check=True)
print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select a GPU runtime first'
print(torch.cuda.get_device_name(0))
# Put curriculum.json and data/<stage>/ under this folder before the next cell.
base = Path('/content/drive/MyDrive/Mentra')
cmd = ['mentra', 'v2', 'run-curriculum', '--curriculum', str(base/'curriculum.json'),
       '--out', str(base/'runs/gpu'), '--device', 'cuda']
# curriculum must use experiment: true; training.precision may be fp32/bf16/fp16.
# On a later connection, add '--resume' (same GPU/runtime required for exact recovery).
# To move runtime types, use a new --out and --from-checkpoint pointing to a passed stage.
subprocess.run(cmd, check=True)
subprocess.run(['python', '-m', 'pytest', '/content/Mentra-Ai/tests/unit/test_experiment_mode.py', '-q'], check=True)
print((base/'runs/gpu/report.md').read_text())
```

Drive is a mounted filesystem; OS rename/flush cannot guarantee remote upload before
a Colab disconnect. After a passed stage, verify its `.sha256.json` against the `.pt`
file on the restored mount. If latest bytes are missing/corrupt, use a verified
previous passed checkpoint and a new run folder. Never overwrite accepted weights.

To reproduce the authorized same/different lesson on letters and numerals, restore
the original accepted V2 backup first, then run the command below with a new output
folder. This driver requires the accepted file hash and acceptance record; it never
initializes a replacement student or refits the tokenizer. It supervises answer
tokens plus EOS while masking prompt labels, reuses native `Session`, includes 15%
verified historical TRAIN rehearsal, and compares the parent, a fixed-budget
correct-answer candidate, and an unrelated prior-TRAIN control. The default budget
is 400 updates of 64 supervised labels per trained arm. Its 256 TRAIN and 128
held-out questions use disjoint operand families; the held-out answers never update
weights. It evaluates the same task wording, not broad instruction generalization.

```bash
python scripts/train_foundation_comparison.py --checkpoint output/v2/sentences/step-00000020.pt --parent-sha256 deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101 --parent-record output/v2/ledger/accepted.json --prior-corpus tests/fixtures/legacy/language/authored.jsonl --out runs/same-different-001
```

The historical corpus above is used only to verify checkpoint ancestry and rehearse
that parent's actual TRAIN sources, not as a new production-curriculum release.
The owner's single-lesson training authorization does not enable all preparation
materials. `protocol.json` freezes criteria before evaluation; `report.json` keeps
all raw outputs, TRAIN/held-out measurements, weight changes, retention losses and
costs. Failed candidates remain separate, and the original accepted checkpoint is
never overwritten. Runtime snapshots preserve completed updates but this bounded
driver does not yet expose exact interrupted-run recovery; retain a stopped run
as incomplete evidence rather than silently repeating its examination.

Local CPU result for `same-different-001` (2026-11-16): **REJECTED**. Each trained
arm completed 400 real neural updates and 25,600 supervised labels, including
3,840 rehearsal labels (15%). The tokenizer and accepted parent were unchanged.

| Exact generated answers | Parent | Candidate | Unrelated control |
|---|---:|---:|---:|
| TRAIN | 0/256 | 207/256 | 0/256 |
| Unseen overall | 0/128 | 72/128 | 0/128 |
| Unseen letters | 0/64 | 37/64 | 0/64 |
| Unseen numerals | 0/64 | 35/64 | 0/64 |

Candidate answer-format compliance was 100%, but unseen accuracy was only 56.25%
(the balanced constant-label reference is 50%, and the predeclared requirement was
80%). Earlier held-out LM losses increased from 7.998841 to 9.087881 for letters
and from 8.079452 to 9.614797 for sentences, exceeding the 0.25 regression limit.
A representative error was `SAME? V | V` -> `DIFFERENT`; another was
`SAME? 8 | 5` -> `SAME`. Response readiness improved, but reliable comparison
transfer and acceptable retention were not demonstrated. The accepted checkpoint
remains `deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101`;
no next lesson is authorized by this failed run. No hosted CI or GPU execution
was used. All raw responses and both final trained checkpoints were preserved
separately from the accepted parent.

The reasoning-primitives loss ablation uses the owner's original ZIP as a read-only
input. It independently re-solves all six tasks and checks all declared file and
record hashes, but trains only `same_different`. The supplied package has 23,999
TRAIN, 2,401 DEV and 2,400 level-4 records; its exact-prompt split checks miss
case-variant and operand-swapped comparison families. The loader excludes protected
evaluation families and previously used comparison questions before forming
656 counterfactual groups (2,422 unique derived TRAIN questions). The original ZIP
is never modified or refitted into a tokenizer. Other skills are not taught.

```bash
python scripts/run_relational_objectives.py --checkpoint output/v2/sentences/step-00000020.pt --parent-sha256 deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101 --parent-record output/v2/ledger/accepted.json --prior-corpus tests/fixtures/legacy/language/authored.jsonl --dataset-zip data/mentra_reasoning_primitives_v01.zip --previous-run runs/same-different-001 --out runs/relational-objectives-002
```

The three lesson arms share the same parent, example-exposure schedule, optimizer
and 340-update budget. Uniform answer-token CE is compared against 80% decision-token
CE plus 20% continuation CE, then that decision loss with a normalized paired
log-odds margin penalty (margin 1, coefficient 0.2). The paired model does not
receive a symbolic equality function at inference. An unrelated prior-TRAIN arm
is a separate control. Each arm sees 24,000 supervised labels, including exactly
3,600 rehearsal labels (15%); actual input tokens and wall time are reported.

Criteria are saved before any model evaluation. The primary paired candidate must
pass fresh private generated-answer accuracy, per-class/domain coverage, strict
length transfer and old-development retention. Supplied level 4 is reported both
as a mixed set and a verified strictly-longer subset. All raw responses remain
unedited. The earlier failed comparison examination is excluded from new teaching
and scoring. `--prepare-only` validates and records the contract; repeat the same
command with `--resume` to continue a registered run. Native optimizer/RNG recovery
occurs from the latest immutable snapshot, without reinitializing the student.

Local CPU result for `relational-objectives-002` (2026-11-16): **REJECTED**. The
primary paired model failed private accuracy, per-class coverage, strict length
transfer and retention. No original accepted checkpoint was overwritten.

| Actual generated answers | Uniform answer loss | Decision-focused | Paired |
|---|---:|---:|---:|
| Fresh private test | 77/128 (60.16%) | 71/128 (55.47%) | 74/128 (57.81%) |
| Supplied DEV subset | 61/128 | 68/128 | 73/128 |
| Supplied level-4 subset | 60/128 | 68/128 | 65/128 |
| Strictly longer subset | 137/253 | 155/253 | 124/253 |

Parent and unrelated-control private accuracy were both 0/128. The private
constant-label reference is 50%. Decision weighting did not beat uniform loss;
the paired term added only 2.34 points over decision-only, below the predeclared
5-point mechanism-benefit threshold, and also remained below uniform loss.
The paired model answered all 32 different-number cases correctly but only 4/32
same-number cases, showing a label bias rather than reliable numerical comparison.
Old letters/sentences held-out losses rose from 7.998841/8.079452 to
11.243176/12.489198 for the paired model. The 0.25 retention limit was exceeded.

All three lesson conditions used identical sample schedules, constant learning
rate 0.0003, 340 actual updates, 24,000 supervised labels, 3,600 rehearsal labels
and 85,710 input tokens. The unrelated control used the same update/label budgets
but 27,200 input tokens. No data, criterion or loss setting was tuned from these
held-out results. This is a single-seed bounded comparison, not a universal claim
about the objectives or the model architecture. Local and fresh-checkout suites
each passed 300 tests with 3 CUDA tests skipped; no hosted CI or GPU execution.
