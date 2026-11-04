# Mentra AI — Teach. Test. Learn. Evolve.

Mentra is an original, incremental teacher–student language-model research project. The objective is to test whether targeted lessons and verified progress can help small models acquire capabilities efficiently.

## Current status: V0.3 bounded teaching experiment

- 254,592-parameter original decoder-only Transformer with UTF-8 byte tokenization.
- V0.1: working train/generate/checkpoint pipeline.
- V0.2: simple sentence generation on a controlled grammar (~90.7% held-out next-byte accuracy; not general English).
- **V0.3:** a local diagnostic teacher selects a weak skill, supplies verified training-only examples, supervises weight updates, and checks retention before selecting a checkpoint.
- V0.3 student answers `Who?` and `Action?` correctly on **12/12 and 11/12** held-out examples respectively (restricted grammar; tiny test).
- **20 automated tests** pass locally.

**Important:** The demonstrated teacher is deterministic, not a larger LLM. An optional Chat Completions adapter can request a lesson plan from a permissioned external LLM but has not been used for a real teaching run. We have not shown advantage over a fixed-curriculum baseline.

## Quick start

Python 3.10+, PyTorch and pytest.

```bash
python -m pip install -r requirements.txt
python -m pytest -q

# Recreate V0.1 foundational weights.
python -m mentra.train --preset micro --steps 20 --data data/foundation.txt --output checkpoints/mentra-v0.1.pt

# Recreate V0.2.
python -m mentra.experiment --preset micro --init-from checkpoints/mentra-v0.1.pt --steps 700 --batch-size 24 --lr 0.001 --eval-every 100 --windows 80 --output checkpoints/mentra-v0.2.pt --report reports/language_v0.2.json

# Train V0.3 with teacher-selected lessons, preserving earlier skills.
python -m mentra.teach --teacher local --cycles 5 --steps-per-cycle 120 --batch-size 16 --output checkpoints/mentra-v0.3.pt --report reports/qa_v0.3.json

# General text generation is still experimental / limited.
python -m mentra.generate --checkpoint checkpoints/mentra-v0.3.pt --prompt 'The farmer' --tokens 100
```

The V0.3 report logs lessons, validation accuracy, accepted/rejected checkpoints, independent final results, and language retention.

### Optional larger-LLM lesson planner

With an approved Chat Completions-compatible teacher API, provide credentials through the environment; never commit them:

```bash
export MENTRA_TEACHER_API_KEY='YOUR_API_KEY'
python -m mentra.teach --teacher chat-completions \
  --teacher-model 'YOUR_APPROVED_MODEL' \
  --teacher-endpoint 'https://YOUR_PROVIDER/v1/chat/completions'
```

This mode has mocked unit tests but **no live integration test**. It sends only aggregate skill validation metrics, never raw evaluation prompts or final test answers. The LLM chooses a bounded skill; training examples are locally generated and verified. Review provider terms, privacy and budget before enabling it.

## Research rules

1. Celebrate incremental wins; never confuse training loss with intelligence.
2. Keep final tests hidden from teacher decisions and checkpoint selection.
3. Save source checkpoints, parameters, test settings and regression measurements.
4. Prefer verified synthetic targets to blindly accepting teacher outputs.
5. Compare against matched-compute baselines before claiming efficiency advantages.
6. The teacher participates in **training only**. Exported student weights run independently.
7. Scale only when evidence justifies it.

See `RESULTS_V0.2.md`, `RESULTS_V0.3.md` and `ROADMAP.md`.


## V0.4a research probe: teacher-authored paraphrase lessons

Mentra V0.3 remains the current official student. An experimental V0.4a lesson attempted to teach equivalent question wordings and check retention. It succeeded on the paraphrases it explicitly taught but **did not improve accuracy on untrained question forms** (38.1% to 28.6% on a tiny 42-example test); therefore **V0.4a was not promoted**. See `RESULTS_V0.4a.md`.

```bash
python -m mentra.paraphrase --init-from checkpoints/mentra-v0.3.pt \
  --steps 400 --batch-size 16 --eval-every 100 \
  --output checkpoints/mentra-v0.4a.pt \
  --report reports/paraphrase_v0.4a.json
```

No external teacher API or paid training service was used. The assistant designed the lesson; weights were updated locally using PyTorch.
