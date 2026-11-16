# Mentra AI

## V2 attempt-first learning (experimental branch)

Working offline machinery is exposed through `mentra v2 academy`. It uses the
existing native V2 Transformer, not another model. Accepted external checkpoints
and the frozen tokenizer are never overwritten. No architecture completion or
engineering fixture grants official Academy mastery.

```powershell
python scripts/verify_attempt_first.py
mentra v2 academy demo --device cpu --out runs/attempt-first-demo
mentra v2 academy validate --manifest data/curricula/engineering_example/manifest.json
mentra v2 academy inventory --root data/curricula --out runs/coverage.json
```

Use a **new output directory** for each demo. The demo writes three lesson runs:
copying, ordered combination with at least 15% supervised-token rehearsal, and an
impossible-answer rejection/rollback fixture. All predictions are actual greedy
neural generations. The tiny untrained student may score zero; copying/joining
use explicitly zero-threshold **engineering-only** transitions so both machinery
paths execute without pretending that the model learned the skills.

Each lesson run writes `contract.json`, pre-update `teaching.json`, immutable
native training checkpoints, cached independent assessments, `report.json` and
`summary.md`. Reports include raw responses/token IDs, help levels, supervised
new/replay tokens, input tokens, optimizer updates, measured parameter changes,
retention, runtime and parent/candidate hashes. `inspect --report <path>` displays
the full record. Engineering success and learning acceptance are separate.

### Preparing and running real lessons

Canonical educational data lives under **`data/curricula/`**, not `datasets/`.
Copy the small `data/curricula/engineering_example/` format, not its content or
zero thresholds. The complete executable contract is in `data/lessons.py` under
`src/mentra/`; `exercise_fixtures.py` also creates a five-level, two-lesson example.

* A version-1 `mentra-exercise-lesson-v1` manifest separates stage, grade, subject,
  skill, objectives, prerequisites, provenance/license, data paths, budgets and
  predeclared graduation/retention thresholds from exercise JSONL.
* Five distinct nonempty partitions are required: `train`, `diagnostic`,
  `validation`, `transfer`, `examination`. Relative paths stay inside the manifest
  directory. Real protected exam files should remain outside Git and private.
* Each exercise needs a stable ID, problem, verified answer, registered evaluator
  (`exact`, `casefold`, `numeric`), explanation, ordered `{level,text}` hints,
  worked steps, difficulty, family/template/generation/source group IDs, skill,
  language, subject and verified/authorized provenance. `illustration` and
  `concepts` are optional. UTF-8 symbols and text diagrams work; photographs and
  other modalities are rejected because no visual encoder is implemented.
* Sources, templates, generation groups and normalized duplicate questions cannot
  cross partitions, including prior-lesson memory. Split related records together.
  Family similarities are reported for independent audit; metadata checks cannot
  establish semantic novelty or factual truth by themselves.
* Dataset authors independently verify labels and license/authorization before
  setting provenance flags. Diagnostic labels become supervision only with
  `hint_policy.diagnostic_feedback=true`. Validation, transfer and examination
  labels never become training or replay. Missing validators/hints fail clearly.
* Manifest `training` controls steps, batch size, gradient accumulation, learning
  rate, clipping, runtime and explicit optimizer `reset`/`continue` policy.
  `replay.fraction` is at least 0.15 for previous-lesson rehearsal. Prompt and
  guidance labels are masked; answers and EOS alone are supervised.
* The existing 53-card draft pack is inventoried as **partial, unapproved and
  unloadable**, not silently converted, authorized or counted as grade coverage.
  Counts include its additional TRAIN banks and separately keyed public diagnostics,
  read from real files rather than declared manifest totals. It still needs
  verified executable records, independent transfer/validation and protected exams.

Continue trusted existing weights (substitute actual paths and SHA-256):

```powershell
mentra v2 academy run --manifest data/curricula/my_lesson/manifest.json --checkpoint checkpoints/student.pt --checkpoint-sha256 <sha256> --ledger runs/academy-lineage/ledger.json --out runs/my-lesson --device cpu
```

For a deliberately new isolated experimental lineage, use `--experiment` instead
of a checkpoint with an `engineering_only` lesson. Experimental roots cannot grant
official graduation. Subsequent lessons use the **same ledger**, whose hash-verified
safe head supplies the weights. Prerequisites require completed evidence from that
lineage; no V1 or engineering competency transfers to official Academy status.
New/failed skills cannot skip prerequisites. A candidate advances only after
new-skill and old-skill gates pass; rejection keeps the previous safe checkpoint.
An imported checkpoint alone does not assert any prerequisite competency.
When importing a trained parent into a **new** non-engineering ledger, supply
`--prior-manifest <previous-lesson-manifest>` for its previous skills (repeatable).
These verified TRAIN/validation baselines provide rehearsal and retention probes,
but do not invent prerequisite graduation. The ledger preserves their data hashes.
Private curriculum sources/exams can live in an ignored `private/` subdirectory
inside their manifest directory; never commit real protected examination material.

Exact exercise recovery uses the **original arguments** plus `--resume`.
`--stop-after N` can deliberately interrupt a predeclared schedule for verification.
Changed data, tokenizer, model, engine or settings are rejected; original attempts
and completed assessments are reused. This does not change the existing V2
`recover` or V1 exact-resume semantics. A crash after sealed-exam reservation
without a saved result fails closed rather than silently re-examining.

```powershell
mentra v2 academy evaluate --manifest data/curricula/my_lesson/manifest.json --checkpoint checkpoints/candidate.pt --checkpoint-sha256 <sha256> --split validation --out runs/public-evaluation.json
mentra v2 academy compare --manifest data/curricula/my_lesson/manifest.json --checkpoint checkpoints/student.pt --checkpoint-sha256 <sha256> --seeds 42 43 44 --out runs/method-comparison --device cpu
```

Protected exams execute only inside gated lesson runs and are reserved against
reuse within a lineage. Keep that ledger; starting a fresh ledger is not permission
to tune against an already observed exam. Public evaluation cannot graduate a skill.
Comparison arms share initial weights, verified targets, supervised-token/update
budgets and seed schedules; the guidance actually shown determines guided training
contexts. Later lineage weights can diverge. Exposure, initial-assessment overhead,
wall time, acquisition, transfer and retention are reported separately per seed.
No method is presumed to win.

The sections below include historical V1 descriptions and older status statements.
They do not override this V2 exercise interface or reopen archived development.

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

### Reasoning Primitives v0.1 — V2 staged learning quickstart

The owner-provided, checksum-verified **28,800-example** pack is committed at
`data/curricula/mentra_reasoning_primitives_v01/` (source commit
`7f640351`). The V2 adapter is
`scripts/import_reasoning_primitives.py`; it creates new native
attempt-first lessons without modifying the original JSONL, V1 code, or any
previously accepted neural checkpoint.

Stage order: **same_different → matching → position → quantity → ordering →
relationships**. The importer preserves original IDs, prompts, answers and
levels, independently checks all 28,800 source labels, and validates exact
file hashes before writing output. The initial CPU pilot selects **30 TRAIN
questions** and **80 DEV questions** per skill, balanced by difficulty level
where available; SAME/DIFFERENT is explicitly balanced by label.

The 80 selected DEV questions are split into 8 diagnostic, 24 validation,
24 transfer and 24 engineering examination questions. These groups are
disjoint and are never used for neural weight updates or coached attempts.
The original 2,400-record, level-4 `test_length` split is **never
included in supervised training or graduation** and remains available only
for a future separate generalization probe. The published DEV data are not
sealed independent exams. The quantity source has only 21 beginner-level
TRAIN examples and just two beginner DEV examples; the adapter reserves
one for transfer and one for examination. All three level families are
required at the same 75% threshold, but a one-question beginner assessment
remains weak evidence; the adapter cannot manufacture stronger Level 1
coverage from this pack.

Original licensing status remains
`original_programmatic_owner_review`, authorized here for the
owner-requested private engineering use, not for wider publication.

The optional neural run must continue from the accepted counting 1–6 lineage
at `runs/quantity-stratified-002`. It clones the verified evidence
into a **new** ledger, continues from the accepted weights and replays only
prior accepted TRAIN examples. Each new stage is gated on 75% transfer,
examination, and retention with a maximum 10-percentage-point retention
drop. A rejected candidate never replaces the safe checkpoint.

From branch `experiment/attempt-first-learning`, run:

```powershell
git pull --ff-only
python -m pytest -q tests/unit/test_reasoning_primitives_import.py tests/unit/test_staged_strategy_student.py
python scripts/import_reasoning_primitives.py --prepare-only --out runs/reasoning-primitives-preview-001
```

Preparation does not initialize weights or change lineage. When the tests
and preparation succeed, explicitly start training with:

```powershell
python scripts/import_reasoning_primitives.py --out runs/reasoning-primitives-001 --continue-from runs/quantity-stratified-002 --steps-per-stage 300 --device cpu
```

For an interrupted run, preserve the original launch and recover using:

```powershell
python scripts/import_reasoning_primitives.py --resume --out runs/reasoning-primitives-001
```

Monitor per-family answer accuracy and the complete prior-skill retention
results, not only falling training loss. Public synthetic graduation remains
engineering-only evidence, never proof of independent general reasoning.

### Normalized split isolation — third attempt preparation fix

The first decision-weighted third attempt **never trained**: all 389 tests
passed (3 CUDA tests skipped), but preparation failed because
`SD-train-00991` (`b compared with U`) and `SD-dev-00189`
(`B compared with u`) normalize to the same prompt. The original generator
guaranteed literal string uniqueness, but the trusted lesson validator
also casefolds and removes terminal punctuation. **Do not relax that guard.**

The importer now chooses each train/dev question using the trusted
`problem_signature` rule. It reserves the normalized prompts from the full
`test_length` split, earlier accepted lessons, and previously consumed DEV
questions from both rejected reasoning runs. Each newly chosen TRAIN/DEV
question must be normalized-unique against every other selected question.
The original JSONL, accepted counting checkpoint, and rejected run artifacts
are unchanged. A complete synthetic retry-preparation regression test
covers all six lessons, and verifies the rare level-1 quantity DEV examples
remain available for transfer and examination.

Because the old `runs/reasoning-primitives-preview-003` directory may
contain partial preparation files, **do not reuse or overwrite it**.
Use fresh names for the corrected attempt:

```powershell
git pull --ff-only
python -m pytest -q
python scripts/import_reasoning_primitives.py --prepare-only --out runs/reasoning-primitives-preview-003b --train-per-stage 120 --exclude-dev-from runs/reasoning-primitives-001 --exclude-dev-from runs/reasoning-primitives-002
python scripts/import_reasoning_primitives.py --out runs/reasoning-primitives-003b --continue-from runs/quantity-stratified-002 --train-per-stage 120 --exclude-dev-from runs/reasoning-primitives-001 --exclude-dev-from runs/reasoning-primitives-002 --steps-per-stage 300 --device cpu
```

Only start the neural training command after the tests and preparation
return successfully. Training remains opt-in, stops at a rejected lesson,
and cannot promote the two old rejected candidates.
### Decision-weighted Same/Different learning (third attempt)

After the two rejected runs, the read-only diagnostic demonstrated that
teacher-forced answer suffix accuracy was 100%, while first-token decisions
were at chance. An isolated in-memory, first-token-only optimizer probe
subsequently fitted four A/B examples and four novel C/D comparisons (4/4
each), without modifying the accepted 1–6 counting checkpoint.

New V2 engineering Same/Different lessons now preregister a
`decision_token_weight` of **16.0**. The native training session assigns 16
times the standard loss weight to the first supervised answer token, while
**all other answer letters and EOS remain supervised at weight 1**. Each
microbatch is normalized by the sum of weighted labels. **Only new
Same/Different TRAIN rows receive weight 16.** Prior accepted TRAIN replay
rows retain weight 1 because their first tokens represent unrelated skills,
not Same/Different decisions. Training metrics report weighted and unweighted
row counts. All other V2 lessons use their exact original unweighted
objective; V1 has not been changed.

This is a controlled engineering intervention, **not** a guarantee of
success. The third attempt holds train size (120), optimizer steps (300),
and parent checkpoint fixed relative to the second attempt. It uses a new
set of DEV questions for Same/Different, excluding the already consumed
questions from **both** previous rejected runs. No original
`test_length` data can be used for training or graduation. The
same 75% per-family transfer/examination and retention gates remain in
force; a rejection stops all later stages.

**Result of attempt 003b:** preparation succeeded and all 392 tests passed
(3 CUDA-only tests skipped), but the candidate was rejected at 50% transfer:
it predicted `SAME` for all 24 transfer questions. No safe checkpoint was
advanced. A source review found that the first-token weight of 16 was also
applied to every prior-skill replay row. Since replay contains unrelated
quantity skills and is budgeted at 40% of raw target labels, this was an
unintended competing gradient. The correction below applies weight 16 only
to new Same/Different rows; prior-skill replay retains the normal weight 1.
This is a plausible contributor, not proof of the only cause.

**Before another training run, audit 003b and test the replay-weight correction.**
Do not launch attempt 004 until this read-only audit is reviewed:

```powershell
git pull --ff-only
python -m pytest -q tests/unit/test_decision_weighted_training.py tests/unit/test_exercise_training.py tests/unit/test_exercise_safety.py
python scripts/diagnose_reasoning_decision.py --runs runs/reasoning-primitives-003b
@'
import json
from collections import Counter
from pathlib import Path

report = json.loads(Path("runs/reasoning-primitives-003b/runs/same_different/report.json").read_text(encoding="utf-8"))
training = report["training"]
history = training["loss_history"]
costs = training["costs"]
replay_ids = set(report["replay_ids"])
uses = costs["examples"]
print("Configured decision-token weight:", report["lesson"]["training"].get("decision_token_weight"))
print("Optimizer updates:", len(history))
print("Recorded scalar weights:", dict(Counter(str(row.get("first_label_weight")) for row in history)))
print("Raw new labels:", costs["new_labels"], "raw replay labels:", costs["replay_labels"])
print("Unique replay examples used:", sum(1 for key, count in uses.items() if key in replay_ids and count))
print("Unique new examples used:", sum(1 for key, count in uses.items() if key not in replay_ids and count))
print("Mean weighted/raw labels per update:", round(sum(row["weighted_labels"] for row in history) / max(1, sum(row["labels"] for row in history)), 3))
'@ | python -
```

Only after reviewing those results should attempt 004 be prepared. It must exclude the DEV questions already consumed by attempts 001, 002 and 003b.

Run the first three preflight commands successfully before starting the
fourth. Do not run if the output directory already exists. Existing
rejected reports and their checkpoints must be retained unchanged. A
failed new candidate remains rejected and does not advance the safe
checkpoint. A future full-pack evaluation must use untouched, independent
questions rather than repeatedly selecting against failed examinations.
### First decision learning check (no checkpoint writes)

The two rejected Same/Different checkpoints show **100% teacher-forced
answer suffix accuracy** yet first-token validation accuracy of 50%.
The second candidate assigns about 67.6% probability to `S` even
when the answer begins with `D`. Low next-token training loss therefore
does not establish that the comparison decision was learned. The original
neural model/trainer are not yet proven defective; the full-word training
objective may underemphasize the first label decision.

`scripts/probe_first_decision_learning.py` loads the verified accepted
1–6 counting checkpoint into memory and optimizes **only the first S/D
answer token**, using four balanced synthetic TRAIN examples. It reports
accuracy before/after on those four examples and on four **untrained**
C/D comparisons. This uses full-vocabulary next-token cross-entropy at
the initial answer position and does not use prior public DEV/examination
questions. It does **not save** a new checkpoint or edit any lineage.
This is an isolated optimizer/signal check, **not** a new curriculum
graduation or a claim of transfer competence.

```powershell
git pull --ff-only
python -m pytest -q tests/unit/test_first_decision_learning_probe.py tests/unit/test_reasoning_decision_diagnostic.py
python scripts/probe_first_decision_learning.py --steps 300
```

Interpretation: if the in-memory student learns all four training
comparisons, the first-token gradient/optimizer path can fit a toy
classification and the next step is designing explicit decision
supervision without sacrificing prior-skill retention. If it fails,
investigate attention, prompt conditioning and gradient flow before
running full reasoning lessons. Unseen C/D results are only a small
diagnostic; even perfect toy transfer does not prove general comparison
understanding. Keep all existing rejected runs and accepted checkpoints.

### Read-only decision-loss diagnosis

The two rejected Same/Different runs had low token-level training loss but
failed to learn the **first** answer label: the second run emitted
`SAME` on all 120 TRAIN examples, 12/12 SAME and 0/12 DIFFERENT on
public validation and transfer. This is **not** a transfer-only failure.
A low teacher-forced character loss is not proof that the first
comparison decision is learned.

The following diagnostic loads both rejected checkpoint files read-only
and uses TRAIN and existing public VALIDATION questions **only**. It
measures the probability of the initial `S` versus `D`, first-token
accuracy/NLL, and teacher-forced **suffix** accuracy/NLL. It does not
start training, modify a checkpoint, evaluate a sealed exam, or
promote any candidate.

```powershell
git pull --ff-only
python -m pytest -q tests/unit/test_reasoning_decision_diagnostic.py
python scripts/diagnose_reasoning_decision.py
```

If suffix accuracy is high but first-token accuracy is near 50%, the
sequence loss mainly reports **spelling** rather than the decision we
care about. That alone cannot prove whether the underlying issue is
loss weighting, insufficient reasoning representations, task format,
or an optimization issue. Inspect the reported probabilities before
changing the training objective or running a third experiment.

### Reasoning retry after SAME-only bias (engineering only)

The first owner-provided pilot in `runs/reasoning-primitives-001`
was **rejected**: SAME 12/12, DIFFERENT 3/12, transfer 15/24 = 62.5%.
Its candidate checkpoint did not graduate. The accepted quantity 1–6
parent remains untouched. Do not repeat the old DEV questions or
relax the per-label mastery gate.

The importer now permits 120, rather than 30, TRAIN questions per skill
(maximum 240), selected deterministically from the **same original
TRAIN** split. This uses 60 SAME and 60 DIFFERENT examples for the
first skill. A separate retry, at the same 300 optimizer steps, uses
`--exclude-dev-from runs/reasoning-primitives-001` to discard all 80
DEV examples prepared for each **attempted** skill. Because the runner
stopped at Same/Different, unattempted stages keep their original DEV
availability, especially the two scarce level-1 quantity questions.
All previous run launch hashes are frozen for the retry and reverified
on recovery. The published `test_length` split stays untouched.

```powershell
git pull --ff-only
python -m pytest -q tests/unit/test_reasoning_primitives_import.py tests/unit/test_staged_strategy_student.py
python scripts/import_reasoning_primitives.py --prepare-only --out runs/reasoning-primitives-preview-002 --train-per-stage 120 --exclude-dev-from runs/reasoning-primitives-001
python scripts/import_reasoning_primitives.py --out runs/reasoning-primitives-002 --continue-from runs/quantity-stratified-002 --train-per-stage 120 --exclude-dev-from runs/reasoning-primitives-001 --steps-per-stage 300 --device cpu
```

Run each line only after the preceding line has passed. A fresh retry
is an **experiment**, not proof that more examples will fix label bias:
review false DIFFERENT predictions, new held-out per-family accuracy,
and all old counting retention before making any learning claim.
Avoid repeating the consumed former examination or promoting rejected
weights. On interruption, resume with
`python scripts/import_reasoning_primitives.py --resume --out runs/reasoning-primitives-002`.

### Split-stratified counting (V2 engineering only)

The first `quantity-consolidation-001` run failed at 40% transfer, despite
training loss decreasing from 3.265 to 0.007. A generator audit found a
significant, inadvertent positional confound: all TRAIN bars began at
positions 0–1, TRANSFER began at 5–7, and EXAMINATION at 8–9. The test
therefore mixed counting with extrapolation to unseen bar positions. Neither
a low loss nor a low transfer score alone diagnoses a rehearsal effect.

The first attempted stratification preparation stopped at a test before
creating a new run: the six-count lesson was still allowed to reuse previously
inspected 1–5 prompts. Commit `bf23c27` now excludes those prompts from
**both** stratified stages. Do not weaken the overlap check.

The opt-in `--stratify-quantities-from` program uses the accepted 1–4
checkpoint from `runs/quantity-extension-002`, not either rejected
quantity-five candidate, with **new** `quantity-five-stratified` and
`quantity-six-stratified` skill contracts. TRAIN and held-out examples
interleave bar starting positions and board widths instead of isolating each
split in a non-overlapping position range. The generator excludes all
previously examined quantity-five questions from the two failed programs.
Counts remain balanced at six scored examples per class for 1–5 and five
per class for 1–6. Tests validate distinct prompts, plausible overlapping
position ranges and the same board symbol vocabulary. Rehearsal remains
at the 40% answer-token target for comparability with consolidation.

The 75% mastery and per-family thresholds, 75% retention minimum, maximum
10-percentage-point decline and previous accepted lesson replay stay in
force. These examples are **public engineering probes**, not an untouched
independent exam; a pass will require later external confirmation.

From `experiment/attempt-first-learning`, use fresh output paths:

```powershell
python -m pytest -q tests/unit/test_staged_strategy_student.py
python scripts/start_staged_strategy_student.py --stratify-quantities-from runs/quantity-extension-002 --prepare-only --out runs/quantity-stratified-preview-002 --train-cases 30
python scripts/start_staged_strategy_student.py --stratify-quantities-from runs/quantity-extension-002 --out runs/quantity-stratified-002 --steps-per-stage 300 --train-cases 30 --device cpu
```

Only run the subsequent command if the prior one passes. The existing
`quantity-consolidation-001` and `quantity-extension-002` artifacts remain
unchanged; never reattempt their consumed exams or replace their accepted
checkpoint. Resume an interrupted new run using
`--resume --out runs/quantity-stratified-002` with default options.

### Consolidate quantity five without losing accepted counting (V2 engineering only)

The first `quantity-extension-002` attempt accepted **quantity-four** at
16/16 transfer, then rejected **quantity-five** despite 16/16 transfer and
15/16 examination. One four-bar exam family scored 2/3, below the 75%
per-family threshold. Previous `quantity-four` validation dropped from
16/16 to 12/16, violating the 10-percentage-point maximum retention drop.
The accepted `quantity-small` validation improved from 12/16 to 16/16.
This is localized interference, not evidence of complete forgetting.

The opt-in `--consolidate-quantities-from` follows the *accepted*
quantity-four checkpoint and carries its verified quantity-small and
quantity-four evidence to a separate new ledger. It does not use the rejected
quantity-five weights or reuse that failed lesson's examination examples.
The new program has two new skill contracts:

1. `quantity-five-consolidated`: quantities 1–5 on new boards (17–19
   positions), with the same dot/bar vocabulary and fixed question wording.
2. `quantity-six-consolidated`: quantities 1–6 on new boards (21–23
   positions), only after quantity-five-consolidated is accepted.

**Rehearsal target increases from 15% to 40% of supervised answer tokens**
for these two lessons. Replay uses only accepted earlier TRAIN examples, not
validation/transfer/examination. Each new scored partition uses 30 disjoint
questions, giving six assessment examples per quantity in the 1–5 lesson
and five per quantity in the 1–6 lesson; a single four-bar mistake no longer
determines the family gate. The same 75% transfer, examination,
per-family, retention, and 10-point maximum drop gates remain active.
This is a new public engineering experiment with two simultaneously changed
factors (boards and rehearsal strength), not an isolated causal test.

From branch `experiment/attempt-first-learning`, use **new** directories:

```powershell
python -m pytest -q tests/unit/test_staged_strategy_student.py
python scripts/start_staged_strategy_student.py --consolidate-quantities-from runs/quantity-extension-002 --prepare-only --out runs/quantity-consolidation-preview-001 --train-cases 30
python scripts/start_staged_strategy_student.py --consolidate-quantities-from runs/quantity-extension-002 --out runs/quantity-consolidation-001 --steps-per-stage 300 --train-cases 30 --device cpu
```

Only proceed after the previous step succeeds. To recover an interrupted
training run, use `--resume --out runs/quantity-consolidation-001` without
source or stage-selection flags. The source ledger and its immutable failed
candidate remain untouched. Engineering graduation does not prove independent
understanding.

### Continue accepted counting weights (V2 engineering only)

In `runs/quantities-003`, Stage 1 counting (1–3 bars) was
`accepted_engineering`: 14/16 on transfer, with every quantity family
at least 75% on transfer. Stage 2 learned 1–3 perfectly in TRAIN but scored
2/5, 2/5, and 0/5 on quantities 4, 5, and 6 respectively, with no correct
4–6 transfer answers. Previous-skill validation retention moved from 68.75%
to 75%; this run did **not** show a catastrophic-forgetting failure.

The new optional `--continue-quantities-from` mode **reuses the accepted
Stage 1 neural checkpoint** and verified original competency ledger,
without retraining Stage 1 or altering its rejected Stage 2 evidence. It
creates a separate, immutable new run with three added stages:

1. 1–4 bars in a fixed board instruction and shared dot/bar vocabulary.
2. 1–5 bars in the same board format.
3. 1–6 bars in the same board format.

Each new stage uses balanced TRAIN quantities and distinct held-out boards;
passing requires the unchanged transfer, examination, per-family and prior-skill
retention gates. Earlier TRAIN exercises are rehearsed. The program stops
after 1–6: changing question formats can be a later, independently tested task.
This is a new teaching hypothesis, not proof of conceptual understanding.

The entrypoint verifies the original launch and accepted ledger, hashes
the source checkpoint and lesson data, requires compatible model architecture,
rejects output paths nested within the source, and copies history into a
**new** ledger. Neither the earlier run nor the accepted checkpoint is overwritten.

The first continuation attempt stopped safely before dataset generation:
the preflight compared a complete checkpoint configuration (including
`dropout`, `norm_eps`, and `rope_base`) to a shorter model specification.
The corrected comparison expands the specification through the same native
`LanguageConfig` validator, then compares all fields strictly. This preserves
architecture integrity rather than bypassing the check.

Use separate output directories from `experiment/attempt-first-learning`:

```powershell
python -m pytest -q tests/unit/test_staged_strategy_student.py
python scripts/start_staged_strategy_student.py --continue-quantities-from runs/quantities-003 --prepare-only --out runs/quantity-extension-preview-002 --train-cases 30
python scripts/start_staged_strategy_student.py --continue-quantities-from runs/quantities-003 --out runs/quantity-extension-002 --steps-per-stage 300 --train-cases 30 --device cpu
```

Only continue when the preceding command succeeds. To resume an interrupted
continuation use `--resume --out runs/quantity-extension-002` without
the `--continue-quantities-from` option. Never retry a rejected run against
its consumed examination; use a new, separately versioned lesson plan.
All assessments remain public engineering fixtures, not Academy certifications.

### Progressive quantity scaffold (V2 engineering only)

The first progressive quantity run (`runs/quantities-001`) scored 27/30 TRAIN
and 11/16 TRANSFER on quantities 1–3. Its incorrect answers included empty
continuations and 1-versus-2 or 2-versus-3 mistakes. It also introduced eight
question phrasings and five bracket types in the first lesson.

A follow-up *spacing-only* simplification failed data preparation, because
the leakage checker correctly normalizes whitespace: different amounts of
padding are not genuinely different examples. **No neural training started**
for that version. Do not relax the cross-partition duplicate check.

The corrected first lesson now uses one fixed question and bracket style and
a 6–9-position board. Each position contains a bar `|` (one item) or a dot
`.` (an empty position). Mentra must count **only the bars**, even as their
positions and the total number of empty positions change. TRAIN contains
ten layouts per quantity (1, 2, 3), balanced across counts. Assessment splits
contain different layouts of the same symbol vocabulary. These are genuinely
distinct examples after whitespace normalization, although counting with
empty slots introduces one explicitly stated visual discrimination task.

The opt-in `--progressive-quantities` program then teaches:

1. Count 1–3 marked bars using one fixed instruction and board representation.
2. Count 1–6 plain bars across varied presentations.
3. Count 1–9 plain bars across varied presentations.
4. Count 1–9 bars among punctuation distractors.
5. Compare numbers, find successors, calculate differences, ratios,
   choose strategies, and apply them to unfamiliar sequences.

Graduation and retention gates remain unchanged. Accepted stages continue the
same native student and rehearse earlier TRAIN examples. A pass is still
engineering-only evidence, not an independent Academy qualification.

Use **fresh run directories** after a successful test-and-prepare sequence:

```powershell
python -m pytest -q tests/unit/test_staged_strategy_student.py
python scripts/start_staged_strategy_student.py --progressive-quantities --prepare-only --out runs/quantities-preview-003 --train-cases 30
python scripts/start_staged_strategy_student.py --progressive-quantities --out runs/quantities-003 --steps-per-stage 300 --train-cases 30 --device cpu
```

Run the next command only if the previous succeeds; for interrupted recovery,
omit the stage-selection flag and use `--resume --out runs/quantities-003`.
Keep `runs/quantities-001` and failed `runs/quantities-preview-002`
untouched as historical evidence.

### Relationship-first training (V2 engineering only)

A failed public copying assessment must not automatically block unrelated
number-relationship learning. Use `--relationships-first` for a fresh,
seven-stage student: quantity → order → successor → difference → ratio →
selection → application. Copy remains available in the original and
foundation-first programs as an independent diagnostic, not a required
prerequisite in this mode. The initial stage has **no copy prerequisite**.
Transfer, public examination, and earlier-skill retention gates remain active;
no thresholds are weakened.

The first public run (relationships-001) rejected quantity transfer at 5/16.
Its generator used one punctuation character throughout TRAIN and a different
character throughout TRANSFER. That confounded presentation change with counting
generalization. The revised generator samples the same distractor vocabulary in
every partition and gives each example a distinct layout. The old run remains
unchanged. These commands use new directories:

```powershell
python -m pytest -q tests/unit/test_staged_strategy_student.py
python scripts/start_staged_strategy_student.py --relationships-first --prepare-only --out runs/relationships-preview-002 --train-cases 30
python scripts/start_staged_strategy_student.py --relationships-first --out runs/relationships-002 --steps-per-stage 300 --train-cases 30 --device cpu
```

Only proceed to the neural command after tests and lesson preparation succeed.
To resume an interrupted run, use `--resume --out runs/relationships-002`
without the program flag. Changing the lesson generator changes the study data,
so earlier and new runs are not controlled architecture comparisons. This is
original public engineering teaching; a pass does not establish independent
Academy mastery or general reasoning.

### Optional foundation-first number training (V2 engineering only)

The original five-stage strategy experiment remains available and its saved runs
are immutable. For a new experiment, use `--with-number-foundations` to insert
three separately gated prerequisites after copying: count visible bars while
ignoring distractors, choose the larger of two numbers (both answer positions),
and name the next whole number when counting forward. Only after these pass
does the student attempt numeric differences, ratios, strategy selection, and
application. Each successful stage reuses the accepted student weights and
rehearses earlier TRAIN examples; failures preserve the prior safe checkpoint.
The test-only examinations are public engineering fixtures, not Academy exams.

First generate and validate the lessons without training:

```powershell
python scripts/start_staged_strategy_student.py --with-number-foundations --prepare-only --out runs/number-foundations-preview-001 --train-cases 30
pytest -q tests/unit/test_staged_strategy_student.py
```

Then start one new neural run under a fresh directory:

```powershell
python scripts/start_staged_strategy_student.py --with-number-foundations --out runs/number-foundations-001 --steps-per-stage 300 --train-cases 30 --device cpu
```

If interrupted, resume with `--resume --out runs/number-foundations-001`
without the flag; the frozen launch file retains the selected program. Results
are in `stage-summary.json`. This sequence is a new hypothesis to test, not
evidence that Mentra understands numbers.

### Prerequisite-gated strategy training (engineering-only)

The original 300-update fresh experiment predicted `ratios` for *all* method
selection examples: 12/12 correct for multiplication and 0/12 for addition on
TRAIN, and 6/6 versus 0/6 on transfer. That is a collapsed constant prediction,
not a learned rule. A lower training loss did not demonstrate generalization.

The staged strategy launcher trains a **new native V2 student** through five
predeclared prerequisites, in the same accepted-weight lineage:

1. Echo a digit from the input, without substituting a fixed answer.
2. Calculate an increase between neighboring numbers.
3. Calculate a multiplier between neighboring numbers.
4. Choose `differences` or `ratios` on **matched contrastive** sequences.
5. Apply the discovered rule to unfamiliar sequences, measuring solutions and
   strategy-selection/intermediate steps independently.

Each stage gets a separate, verified lesson with train/diagnostic/validation/
transfer/public-engineering examination partitions. It uses attempt-first
teaching, graduated hints, explicit worked guidance, and at least 15% old-skill
replay for subsequent stages. Gates enforce >=75% transfer and examination
accuracy **for every family** plus previous-skill retention. If a prerequisite
fails, later stages are NOT trained and the previous safe checkpoint remains.
Synthetic examinations are not official protected Academy exams.

Create a full set of validated lessons without neural training:

```powershell
python scripts/start_staged_strategy_student.py --prepare-only --out runs/staged-preview-001
```

Train from fresh weights, with a new output directory:

```powershell
python scripts/start_staged_strategy_student.py --out runs/staged-strategy-001 --steps-per-stage 300 --train-cases 12 --device cpu
```

The command prints each stage's independent transfer accuracy, accuracy by
family, most frequent predictions and first/last loss. It saves checkpoints,
lesson receipts and `stage-summary.json`. A rejection is diagnostic evidence,
not a broken run or permission to inspect/retry sealed official examinations.
To resume the **original** immutable run after an interruption:

```powershell
python scripts/start_staged_strategy_student.py --resume --out runs/staged-strategy-001
```

The 300-step budget may be insufficient for some steps. This tests whether the
native model can acquire each prerequisite at all; it does not establish general
reasoning, nor does it recycle previously rejected candidates into safe weights.


### Fresh native strategy student — real training and replay-safe checkpoints

Use this independent V2 engineering launcher to initialize **new neural weights**,
freeze a tokenizer sourced from TRAIN examples only, teach discovery strategies,
and assess solution/strategy transfer separately. It uses the existing native
Transformer and controlled Academy runner, not a pretrained chatbot or an
external inference service. All checkpoint roots, original lesson partitions,
candidate weights and reports are stored under a fresh output directory; no
existing accepted checkpoint or V1 file is changed.

Preview the generated curriculum without training:

```powershell
python scripts/start_fresh_strategy_student.py --prepare-only --out runs/fresh-strategy-preview
```

Train a new student. The command prints the exact Step 0 checkpoint path and
SHA-256, model shape, planned steps and live immutable checkpoint progress,
followed by first/last loss, candidate checkpoint, raw train/transfer examples
and separate solution/strategy metrics. It never treats synthetic public
examinations as official independent graduation evidence.

```powershell
python scripts/start_fresh_strategy_student.py --out runs/fresh-strategy-001 --steps 300 --train-cases 12 --device cpu
```

For a short end-to-end machine check without pretending the student has learned
the skill:

```powershell
python scripts/start_fresh_strategy_student.py --out runs/fresh-strategy-smoke-001 --steps 3 --train-cases 2 --width 32 --layers 1 --batch-size 2 --device cpu
```

For interrupted runs, rerun the *same immutable schedule*:

```powershell
python scripts/start_fresh_strategy_student.py --resume --out runs/fresh-strategy-001
```

Do not reuse an output directory to start a new student. Candidate rejection
is a normal scientific result; the previous Step 0 checkpoint remains safe.
The exercise corpus is programmatically checked, original **engineering data**
with only addition and multiplication series. The strategy target includes
selecting differences/ratios **and performing the first intermediate
comparison**; teacher discovery phases enter guided training contexts while
final answers remain the supervised targets. More diverse, independently
verified lessons and controlled comparisons are needed before claiming
reasoning or transferable strategy learning.


### Strategy learning: discover the rule

Native V2 can now teach **two separate targets** within one lesson:
(1) a subject-matter solution and (2) a reusable problem-solving strategy.
The lesson's optional `strategy_learning` manifest contract declares its
strategy ID, both required targets, and separate nonzero transfer/exam gates.
Each `strategy` exercise annotation supplies the five teacher-authored phases
`notice → compare → hypothesize → verify → apply` and a suggested review phase.

First independent attempts receive no teacher explanation. Guided attempts
reveal discovery hints progressively; the original answer remains a separate,
masked supervision target. Each optimizer update on a strategy lesson trains
both target types, with token exposure counters and blind per-target scores.
Feedback's `review_phase` is explicitly **teacher annotation, not inferred
neural reasoning**. A correct number answer cannot conceal failed strategy
transfer. Existing lessons without strategy metadata retain their old behavior.

Preview the original engineering fixture without training:

```powershell
python scripts/demo_strategy_learning.py
```

Run **real candidate neural updates** with an entirely fresh output directory:

```powershell
python scripts/demo_strategy_learning.py --native --out runs/strategy-pilot-1 --device cpu
```

It prints solution/strategy transfer metrics and writes checkpoint/response
evidence. The 40 synthetic records are engineering-only examples, **not**
KICD-approved lessons or sealed examinations. A demo that executes correctly
does **not** establish strategy learning; meaningful claims require independent
curriculum data, contrastive explanations and unfamiliar transfer tasks.


### Main educational curriculum — KICD-aligned original lessons

The **primary educational dataset** is now `data/curricula/kicd_aligned_v1/manifest.json`, recorded in `data/curricula/active_curriculum.json`. It contains 36 original, selected-skill lesson cards for PP1–Grade 3, with 432 train exercises, 180 public development questions and progressive feedback. These lessons use everyday Kenyan life (greetings, reading, counting, shopping with KSh, Kiswahili, plants and the environment).

KICD's official designs guide the learning area, grade and strand alignment; the question wording is original and **not copied from KICD**. This is not a complete PP1–Grade 3 syllabus and is not KICD-approved. Original drafts still require teacher review; public diagnostic keys do not count as protected independent examinations. Written prompts do not assess oral or practical competencies.

The previous `data/curricula/attempt_first_v1/` F1 symbolic examples and F1 GitHub workflows are retained **for neural engineering research only**, not as the school curriculum. Do not infer educational progress from those F1 training results.


### Attempt-first F1-01 native learning pilot (engineering-only)

The Academy lesson-card pack in \`data/curricula/attempt_first_v1/\` is a
draft inventory: it is **not** a loadable five-partition lesson and its
training approval flags remain false. Use this isolated experimental pilot
first. The launcher verifies the F1-01 input-mapping labels from the current
dataset, creates distinct *local* train/diagnostic/validation/transfer/exam
exercises, and trains the actual V2 neural student with bounded updates:

\`\`\`powershell
python -m pip install -e ".[dev]"
python scripts/start_attempt_first_pilot.py --device cpu --steps 24
\`\`\`

For a paired two-seed attempt-first/teach-first check (more CPU work):

\`\`\`powershell
python scripts/start_attempt_first_pilot.py --device cpu --steps 24 --compare
\`\`\`

A unique \`runs/F1-01-pilot-*\` directory contains the model checkpoint, raw
attempts, numerical metrics, independently attempted local evaluations,
engineering-only ledger, and \`pilot-summary.json\`. A failed transfer gate is
a valid negative result; the safe checkpoint remains unchanged. The assessment
items are generated by a visible pilot script and **are not protected Academy
exams**. The pilot never marks the 53 draft cards trained, never writes into
accepted checkpoints, and never demonstrates official grade graduation. For
full Academy training, first convert/review the cards into independently
verified five-partition lesson manifests with protected evaluations.


**Data location policy (2026-11-15):** `data/curricula/` is the single source of truth for V2 teaching materials and native training corpora. `tests/fixtures/legacy/` stores historical Academy exercises, public remediation evidence, and disposable V2 test corpora, not approved production training data. The former top-level `datasets/` was retired. Historical evidence from earlier Git revisions retains its original paths. V1 student code and lesson code are unchanged.



V2 staged training is isolated from accepted project weights. Existing V2 defaults
remain locked; custom optimizer, seed, model, device or precision settings require
`"experiment": true` in the curriculum (or `v2 train --experiment`). That mode has
no default time cap; set `training.max_runtime_seconds` to bound it. Every setting
and the frozen tokenizer hash are stored in native checkpoints. CPU uses FP32;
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
