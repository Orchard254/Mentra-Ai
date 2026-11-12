# Mentra AI

**An independently trained general-purpose AI model, designed for more efficient learning and reasoning.**

Mentra is **not** a wrapper around an existing pretrained model. We train the project's own neural weights from a documented initialization; outside LLMs may later provide independently checked lessons, but must never be silently substituted for the student.

**Reality check:** This is a *clean, working engineering foundation*, not an intelligent general-purpose model or a proven data-efficient learning breakthrough. The initial learner is the original small causal Transformer with a UTF-8 byte tokenizer. Every scientific claim needs held-out evaluation and matched baselines.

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

Resume **exactly the saved training process**:

```bash
mentra train --train-file datasets/examples/train.txt --val-file datasets/examples/val.txt \
  --output-dir output/first-run --max-steps 40 --eval-every 5 --context-size 32 \
  --resume-from output/first-run/latest.pt
```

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

1. [AI agent instructions](AGENTS.md) — **mandatory for autonomous coding agents**.
2. [Product vision](docs/product/VISION.md) — what Mentra is meant to become.
3. [Architecture](docs/architecture/OVERVIEW.md) and [ADRs](docs/architecture/adr/).
4. [Engineering rules](docs/engineering/WORKFLOW.md) — what counts as a finished change.
5. [Research evidence index](research/INDEX.md) — prior successes, negative results and archive provenance.
6. [Current task](agents/tasks/NEXT.md) — the next capability increment; not another version-number experiment.

## Archive and model weights

The **pre-rebuild repository** is preserved at commit [`606169f`](https://github.com/Orchard254/Mentra-Ai/tree/606169f40461ac0fc3e27b7f38beade5edcd1df1), with the convenience branch [`archive/pre-rebuild-2026-11-12`](https://github.com/Orchard254/Mentra-Ai/tree/archive/pre-rebuild-2026-11-12). It includes the historical Python modules, protocols and benchmark evidence. These are **not** deleted from Git history. Historical checkpoint binaries are **not** included in that Git revision and require separately hash-verified restoration; see [checkpoint policy](docs/operations/CHECKPOINTS.md).

No one needs to manually write project code: agents should implement and validate changes in branches, then merge after checking safety and evidence. The owner supplies external access (for example, Colab sessions or API credentials) and approves paid computing, but should not be asked to modify source files.
