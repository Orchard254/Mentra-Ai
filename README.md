# Mentra AI

**An original neural student educated continuously through a Kenya-inspired curriculum: teach one lesson, examine mastery, preserve prior knowledge, then advance using the same evolving weights.**

Mentra is **not** a wrapper around an existing pretrained model. We train the project's own neural weights from a documented initialization; outside LLMs may later provide independently checked lessons, but must never be silently substituted for the student.

**Owner-defined training mission:** [MENTRA ACADEMY — binding learning contract](docs/product/LEARNING_CONTRACT.md). Training material is divided into prerequisite-based lessons (starting K0 alphabet, then K1 blending, K2 relationships and eventually original short compositions), with unseen exams, accepted checkpoint lineage and previous-skill retention after every lesson. **This learning pathway is a product requirement, not an optional research test.**

**Reality check:** This is a *clean, working engineering foundation*, not an intelligent general-purpose model or a proven data-efficient learning breakthrough. The initial learner is the original small causal Transformer with a UTF-8 byte tokenizer. Every scientific claim needs held-out evaluation and matched baselines.

## What makes Mentra Academy's teaching method different

Many language models are initially trained by predicting tokens from large, mixed text corpora and may later receive instruction tuning or preference/reward-based training. **Mentra's intended primary learning pathway is not an indiscriminate corpus-first prerequisite to its first lesson.** Start with independently verified, prerequisite-based education of one persistent student, then assess whether earlier knowledge helps it learn later operations and concepts.

**Two distinct roles for examples:** `m + a → ma`, then `ma + ma → mama` *illustrate reuse* of previously known symbols, a composed unit and the combination operation. **Varied demonstrations** such as `d + a → da`, `b + o → bo` and `k + i → ki` are intended to *teach the general combination rule*. Only successful unfamiliar, independently held-out combinations demonstrate the model learned to apply that rule; reproducing the taught examples alone does not.

At each lesson, measure **new acquisition, rule generalization, how prior mastery affects next-skill learning, and earlier-skill retention**. Temporary scratch/control students may test causal transfer, but the product is one continuing neural lineage. This difference is primarily in **lesson organization, progression and verification**; it does **not** assert that Transformers, backpropagation, next-token loss or existing LLM research cannot support curricula. Larger licensed language corpora can supplement later competencies, not displace K0/K1.

See [the binding Academy contract](docs/product/LEARNING_CONTRACT.md) for exact teaching, transfer and examination requirements.

## First Academy lesson: raw pattern prerequisites (candidate only)

**Owner correction, 2026-11-12:** We originally started with English questions about uppercase/lowercase before the student knew the alphabet, its arrangement or its size. The resulting native student answered "uppercase" to all 52 familiar case examples and failed 20/20 public diagnostic questions. Lower teacher-forced loss did **not** establish the intended learning. See [ADR 0005](docs/architecture/adr/0005-novice-pattern-prerequisites.md) and the [binding contract](docs/product/LEARNING_CONTRACT.md).

Mentra's updated owner-approved sequence is **K0.P0 copying → K0.P1 SAME/DIFFERENT → K0.P2 ordered JOIN → K0.P3 REVERSE/REPEAT → K0.P4 symbolic relations → K0.A0 alphabet order → K0.A1 alphabet size 26 → K0.A2 uppercase/lowercase → K1 words**. Both P0 and P1 have code, but **P1 is an explicitly research-only same-weight trial**, not accepted curriculum progression. Stages P2 onward are blocked, and real promotion still needs an independently protected exam and parent-lineage checks. The early 495 public English-answer exercises remain available for negative controls but are not the initial classroom data.

```powershell
py -m mentra academy-plan
py -m mentra academy-foundation-train --train-file datasets/academy/foundation/k0_p0_train.jsonl --val-file datasets/academy/foundation/k0_p0_validation.jsonl --output-dir output/foundation-p0 --steps 100 --eval-every 20 --batch-size 8 --d-model 32 --n-heads 4 --n-layers 1 --context-size 16 --device cpu
py -m mentra academy-foundation-evaluate --checkpoint output/foundation-p0/candidate.pt --data-file datasets/academy/foundation/k0_p0_diagnostic.jsonl --split diagnostic
```

This **raw-symbol next-byte student** starts with native project-owned random weights. P0 tests whether it can echo the next glyph; an exact last-symbol-copy strategy already scores 100%, so even P0 accuracy near 100% **does not prove pattern abstraction or alphabet knowledge**. The next P1 experiment asks whether Mentra can learn an identity relation (same versus different) with balanced single-byte labels, novel symbol pairs, held-out lesson symbols and P0 retention; the command syntax is itself introduced by examples. See [ADR 0006](docs/architecture/adr/0006-relational-foundations-before-language.md). The checkpoint is always a candidate (never automatically accepted).

The legacy English-question command academy-train now **fails closed** unless a researcher explicitly adds --research-only to reproduce historical results. That opt-in never marks a checkpoint as accepted or unlocks a stage. The normal train --resume-from remains protected exact-same-corpus recovery, **not** new-lesson progression.


### Research-only P0 → SAME/DIFFERENT continuation

Use an existing P0 `candidate.pt` from the prior raw-symbol run. **This loads the same weights**, starts a new optimizer for the new lesson, and does not mark the checkpoint as accepted:

```powershell
py -m mentra academy-relation-train --train-file datasets/academy/foundation/k0_p1_train.jsonl --val-file datasets/academy/foundation/k0_p1_validation.jsonl --parent-checkpoint "output/foundation-p0-20261112-112059/candidate.pt" --p0-diagnostic datasets/academy/foundation/k0_p0_diagnostic.jsonl --output-dir output/relation-p1-research --research-only --steps 200 --eval-every 20 --batch-size 8 --device cpu
py -m mentra academy-relation-evaluate --checkpoint output/relation-p1-research/candidate.pt --data-file datasets/academy/foundation/k0_p1_diagnostic.jsonl --split diagnostic
```

The notation `a|a=1`, `a|b=0` is introduced as verified example/answer pairs, **not assumed English knowledge**. Novel diagnostic symbols are withheld from the *P1 training examples* but appeared in P0 copy training; this must not be described as vocabulary never seen by the student. Report balanced accuracy and both class recalls, not just pooled accuracy. A constant `0` baseline scores 22/28 on the deliberately unbalanced diagnostic due to its added novel negative pairs.

## Permanent module ownership for AI agents

**16 subsystem boundaries are registered; 10 have active code and 6 are reserved.** The [machine-readable domain registry](architecture/modules.json), [module map](docs/architecture/MODULES.md), and [architecture decision](docs/architecture/adr/0003-subsystem-contracts.md) specify every stable folder, canonical first file and individual test path. The tests reject unregistered flat code, numbered/temporary modules and missing tests when a mechanism is activated. We intentionally do **not** create empty Python placeholders for hypothetical features. The external commands `mentra doctor|train|generate|inspect|evaluate` stay unchanged.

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
