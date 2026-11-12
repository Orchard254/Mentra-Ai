# Mentra modular continual-learning runtime (experimental)

**Status: executable engineering infrastructure, not a validated lifelong-learning model.** This module trains actual neural adapter weights on the existing `MentraLM` decoder. It does **not** store or retrieve answers from a database. The user-provided task labels and requested task/route identity are still required.

## What this enables today

- Load an authentic `MentraLM` source checkpoint (`utf8-bytes-v1`) and freeze its neural weights.
- Train a small residual neural adapter for one new skill using only that skill's training examples; optionally reuse frozen features from earlier skill adapters with trainable gates.
- Validate on a disjoint prompt split and require two consecutive checkpoints passing **free-running exact-match**, rather than treating a low teacher-forced loss as mastery.
- Refuse to export an unqualified model by default, while preserving a failure report. An explicit `--allow-unqualified` option exists for exploratory diagnostics **only**.
- Save and resume the model as a new checkpoint; append a later skill **without loading any old training file**. Original base parameters and older adapters are checked for mutations and stay frozen.
- Run prompt completion through a selected learned route, with a maximum generation budget.
- Record the actual new-skill optimization steps, unique train examples, label presentations, CPU time and model parameter count. Refuse overlapping train/validation/test prompts **within** each new skill.

## Native neural readout and checkpoint compatibility (current)

New skills now use a zero-initialized **trainable rank-16 vocabulary readout** in addition to hidden adapters. The native source output head stays frozen. The extra readout makes it possible to adapt output bytes without overwriting shared lexical weights, but the measured two-seed active/passive role benchmark **did not qualify any learner or establish reliable transfer**. The core still refuses an unqualified skill by default.

Exports use checkpoint schema v2. Original v1 neural checkpoints are still loadable with exactly identical outputs and with **no** newly invented readout weights (`readout_rank=0`). On resume the readout rank is inherited automatically, so existing checkpoint users need not supply an extra argument. For a new model the default is min(16, the native hidden width); pass `--readout-rank 0` for original v1 training semantics. An older model marked unqualified cannot be resumed into a qualified chain except in explicit `--allow-unqualified` development mode. Manifest data files must stay inside the manifest directory.

See [native role-transfer diagnostic](docs/research/NEURAL_TRANSFER_DIAGNOSTIC_2026-11-12.md) and raw [seed 722](benchmarks/native_role_binding_dev_722.json) / [seed 723](benchmarks/native_role_binding_dev_723.json) evidence. The original official V0.3 model weights are still not available in GitHub; no new release checkpoint exists.

## Requirements

Python 3.10+ and the PyTorch version used by your checkpoint. No third-party API, teacher service, database or paid GitHub Actions service required. Use CPU threads appropriate to your machine. The original `MentraLM` source checkpoint **must exist**; this repository's official V0.3 model weights are not distributed in Git.

## Dataset format

Create one UTF-8 JSONL file for each `train`, `val` and `test` split. Each row has an explicit `prompt` and expected `answer` string. The completion must fit the model's context window, including a trailing newline (added by the runtime). Example row shape:

```json
{"prompt":"<your instruction and context>\nAnswer: ","answer":"<the correct short answer>"}
```

The training tool **does not** know the correct answer from an oracle; it uses only supplied target bytes. When you design a research benchmark, keep evaluation and unfamiliar structures independent of training. A task route is not automatically discovered; its identifier is supplied in the manifest. Long-form generation is currently constrained by the small native model and short context.

For a new skill, put these files in one directory and create `manifest.json`:

```json
{
  "skills": [
    {
      "name": "your_skill_name",
      "train": "train.jsonl",
      "val": "val.jsonl",
      "test": "test.jsonl"
    }
  ]
}
```

## Start a new skill

```bash
python -m mentra.continual train \
  --base checkpoints/your_verified_source.pt \
  --manifest path/to/manifest.json \
  --checkpoint checkpoints/mentra-stage1.pt \
  --report reports/mentra-stage1.json \
  --rank 8 --steps 500 --batch-size 8
```

After stage 1 is qualified, create **a new manifest with only the next skill's files**, then resume:

```bash
python -m mentra.continual train \
  --resume checkpoints/mentra-stage1.pt \
  --manifest path/to/next_skill/manifest.json \
  --checkpoint checkpoints/mentra-stage2.pt \
  --report reports/mentra-stage2.json \
  --rank 8 --steps 500 --batch-size 8
```

The old training files are **not needed** to resume. Neither existing checkpoints nor reports are overwritten.

Inference after qualification:

```bash
python -m mentra.continual ask \
  --checkpoint checkpoints/mentra-stage2.pt \
  --skill your_skill_name \
  --prompt 'Your input here: ' --max-bytes 40
```

To measure whether reusing earlier neural modules helps, perform a preregistered, matched experiment with `--reuse no` from the **same original source checkpoint** and the same skill/data schedule. The disabled-reuse variant does not use earlier adapters during a new task's forward pass; older skills remain saved. Reuse gates by themselves do not establish transfer.

## Evidence and boundaries

The local test suite verifies actual gradient updates, frozen source and previous adapter integrity, successful checkpoint roundtrip, resuming after the old dataset is deleted, strict prompt split checks, and fail-closed refusal of an unmastered new skill. The tests use short synthetic smoke examples to exercise code paths; those examples do not establish real-world learning.

**Not yet achieved:** native five-skill retention at a meaningful heldout threshold, lower per-skill label/compute costs than strong scratch controls, generalization to unknown rule families, shared-weight plasticity, automatic task discovery, long-context language skill, or an independently confirmed final student. Each new skill introduces parameters, so memory is bounded per skill but grows across skills; the growth must be measured against independent-model controls.

This feature belongs in the experimental core and does not replace Mentra's stable official checkpoint or scientific graduation gates. It is deliberately not a teacher/chatbot or an FAQ retrieval app.

## Strict old/new example isolation (opt-in)

To prevent a later skill from training on the **same underlying input sentence** with a differently worded question, use `--strict-disjoint` for the first skill **and every resume**. Every JSONL item must include a `source_text` field exactly representing the shared raw stimulus and appearing in the prompt, e.g.:

```json
{"source_text":"Asha helps Omar.","prompt":"Asha helps Omar. Who acts? ","answer":"Asha"}
```

The trainer verifies source-text hashes across train/validation/test and old/new skills, including prior skill sessions. It stores only SHA-256 fingerprints in the neural checkpoint and rejects old/duplicate/missing source evidence **before training**, even if the prompt question differs. Existing checkpoints without fingerprints cannot be upgraded to verified strict provenance retrospectively; start a new chain. This verifies exact declared raw inputs only, not semantic paraphrases, honest source labels, upstream source-LM corpora, or independent heldout generalization. Without the flag, no cross-skill raw-input-disjointness claim should be made.

Development evidence: [disjoint actor/recipient reuse](docs/research/STRICT_DISJOINT_REUSE_DEVELOPMENT_2026-11-12.md). A conditional positive-reuse advantage on two already-exposed seeds is **not** a five-skill lifelong-learning breakthrough.
