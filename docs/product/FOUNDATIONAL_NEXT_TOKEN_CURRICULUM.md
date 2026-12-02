# Foundational next-token curriculum

## Scope and current implementation (source-verified)

This is **Mentra V2 infrastructure**, not a new student, tokenizer, architecture, training run, or accepted skill. It precedes structured knowledge acquisition. **No training, experiment, weight update, checkpoint promotion, or accepted-ledger change is performed by this implementation.** Task 2 corrects the learning progression and adds safe candidate-to-candidate continuation; still no training is run here.

Current accepted truth is read at runtime from `output/academy/ledger/accepted.json` and verified by `mentra.curriculum.planner.accepted()`. The canonical current-checkpoint note is `docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`. The existing accepted V2 `mentra-native-v2`, `foundation`, frozen **4,096-token ByteBPE**, tied-head `LanguageModel`, `weights_sha256`, `checkpoint_sha256`, `torch.load(..., weights_only=True)`, strict `restore_model`, immutable `save`, `file_sha256`, `weights_digest`, and `record_decision` are reused. No old archived checkpoint is silently substituted. `ByteLevelTokenizer` changes **encoding only**: it wraps the same frozen tokenizer payload and bypasses BPE merges; it does not case-fold or change token IDs/specials. **No architecture/tokenizer change.**

### Existing capability found before changes

- `src/mentra/modeling/language.py`: `LanguageModel.forward` is causal (`F.scaled_dot_product_attention(..., is_causal=True)`, causal mask), returns `[batch, sequence, vocab]` logits, computes `F.cross_entropy(..., ignore_index=0)`, ignores **PAD=0**, and preserves output units. `model.eval()`/`no_grad` evaluation restores model state.
- `src/mentra/tokenization/bpe.py`: `PAD=0`, `BOS=1`, `EOS=2`, `DOCSEP=3`, `BYTE_OFFSET=4`; UTF-8 byte fallback; frozen `ByteBPE`. `src/mentra/tokenization/byte_level.py`: existing `ByteLevelTokenizer` raw-byte wrapper. **No new tokenizer.**
- `src/mentra/data/documents.py`: `windows()` already builds `[BOS, ...]`, applies `x=ids[:-1]`, `y=ids[1:]`, pads targets with PAD, and never packs across documents. `answer_windows()` is a separate answer-masked dialogue path and is **not** used by this curriculum. `answer_masked=false`. The shared document validator's duplicate check no longer case-folds; **uppercase and lowercase are distinct**.
- `src/mentra/training/language.py`: `LanguageOptions`, `train`, `answer_masked`, `replay_percent=15`, seed `42`, `foundation`, existing `ByteBPE`; native backpropagation/AdamW; **fresh AdamW per new lesson**; `_continuation` (new lesson) vs `resume_from` (exact recovery) distinction; `origin` parent + `replay_ids` + `retention_ids`; immutable checkpoint `save`; `engine_fingerprint`. Only a `answer_masked=false` letter-level tokenizer compatibility was added previously; no optimizer/model rewrite.
- `src/mentra/evaluation/language.py`: `next_token_metrics`, `assess`, `sample`; `src/mentra/inference/language.py`: native `sample`. **Limitation/gap:** those general-purpose tools report loss not this stage matrix, `sample` applies UTF-8 continuation masking. This curriculum's evaluation does not reuse `sample`, applies **no grammar constraints**, and marks unavailable metrics `not_applicable`.
- `src/mentra/artifacts/checkpoints.py` + `src/mentra/artifacts/language.py` + `src/mentra/curriculum/planner.py`: existing safe checkpoint loading/lineage/hashes/accepted validation; no accepted artifacts touched.
- `src/mentra/training/continuation.py`: existing `continue_lesson` can promote via `record_decision`. **Not used.** This curriculum's `train_foundational` / `continue_foundational_stage` call native `train` directly with isolated output, **no ledger writes, no `record_decision`, no promotion.**

**Existing next-token capability:** genuine causal next-token training/evaluation already exists. **Gaps addressed:** corrected Stage-1/Stage-2 progression; `not_applicable`; separated first-token / non-EOS / EOS / full-completion; stage-1 unfamiliar `not_applicable`; multiple disjoint held-outs; strict candidate-to-candidate lineage + hash verification; previous-foundational TRAIN replay; earlier-stage retention re-evaluation; no accepted fallback. Structured knowledge acquisition is not started.

## Progressive curriculum

`mentra.data.next_token.make_foundational_curriculum()` deterministically constructs progressive causal-next-token documents (seed `42`, schema `mentra-foundational-next-token-v1`, `CC0-1.0`, explicit original provenance, `approved=true`, no external data). Pure; file output requires explicit `write_foundational_curriculum(directory)`. `answer_prefix=""`, `answer_masked=false`, bare ASCII letters only; no instruction prompt, arrow, `DOCSEP`, `BOS`, `EOS`, answer field, hardcoded output, or raw `.txt`. Simple readable JSONL.

Generated isolated artifacts (not accepted artifacts):

- `datasets/curricula/foundational_next_token/train.jsonl`
- `datasets/curricula/foundational_next_token/heldout.jsonl`
- `datasets/curricula/foundational_next_token/curriculum.json`

`stage` remains native `letters`; **`curriculum_stage` = sequence length**. `case` is `uppercase`/`lowercase`. Native document IDs/families/template families and SHA-256 hashes are strict; disjoint held-out IDs/families/templates and no normalized-text overlap are enforced; case preserved. Training order is stage 1→26. **Advancement is not automatic.**

### Corrected stage structure

| Stage | Length | Training | Held-out |
|---:|---:|---|---|
| **1** | 1 | **all 26 uppercase + all 26 lowercase individual letters** as separate documents `A, a, B, b, …, Z, z` | **empty**: all 52 letters are taught; no disjoint single-letter held-out exists; stage-1 evaluation measures all 52 letters; unfamiliar-prefix = `not_applicable`; no-leakage still enforced |
| **2** | 2 | adjacent case-preserving pairs `AB, ab, BC, bc, …, YZ, yz` | disjoint non-adjacent + reverse-adjacent combinations + alternate starting positions; multiple held-outs per case; never canonical training text |
| **3** | 3 | `ABC`, `abc` | disjoint rotations + reversed + unfamiliar combos; never canonical training text |
| … | … | progressive full-prefix `A…n` / `a…n` | disjoint rotations/reversed; separate |
| **n** | n | `ABCDEFGHIJKLMNOPQRSTUVWXYZ[:n]`, `abcdefghijklmnopqrstuvwxyz[:n]` | disjoint rotations/reversed |
| **26** | 26 | `ABCDEFGHIJKLMNOPQRSTUVWXYZ`, `abcdefghijklmnopqrstuvwxyz` | disjoint rotations/reversed; never canonical |

- Stage-1 single-letter training teaches `BOS→letter` + `letter→EOS`; **not proof of general continuation**.
- `A`/`a`, `AB`/`ab`, … uppercase/lowercase token IDs remain **distinct**; no case folding.
- No `"ABC"->"ABC"` identity-copy task; no instruction-answer training.

## Genuine autoregressive next-token objective (not copying)

For a raw sequence `ABC`, with `A`, `B`, `C`, `EOS`, `BOS`, `PAD`, `DOCSEP` represented by actual token IDs, the existing mechanism is:

```text
tokens x = [BOS, A, B, C]
targets y = [A,   B, C, EOS]
```

Explicitly:

```text
BOS   -> A
A     -> B
AB    -> C
ABC   -> EOS
```

Targets are shifted by one **within each document**. There is no separate `"ABC" -> "ABC"` identity/copy answer task, no instruction wrapper, no answer-only default, and no hardcoded inference output. PAD is context padding only where a row ends; **PAD targets are ignored**. `DOCSEP` is **not inserted**; no window crosses `EOS`/document boundaries; no manual `DOCSEP`. `ByteLevelTokenizer` raw letters are used while checkpoint tokenizer payload/SHA remains frozen; no silent fallback to BPE merges; `answer_masked=false`; `answer_prefix=""`. A single-letter document `A` produces `BOS -> A` and `A -> EOS`; distinct `a`.

## Read-only evaluation

`src/mentra/evaluation/next_token.py`; non-promoting gate `src/mentra/evaluation/progression.py`. No gradients, no model/checkpoint/ledger writes, previous `model.training` restored; targets used only after scoring; no retry, no answer correction, no output masking, no grammar constraints, no UTF-8 repair, no hardcoded expected output, no other model/teacher.

**Unavailable metrics are explicitly `not_applicable`, never `0`, never silently passed.**

Separate signals:

- **direct first-token prediction** + **non-EOS next-token accuracy** + **EOS termination** + **full autoregressive completion** are distinct;
- `evaluate_next_token(...)`: exact next-token accuracy on every non-PAD shifted target; `non_eos_next_token_accuracy`; `eos_accuracy`; `loss` + `perplexity`, token-weighted with `ignore_index=PAD`; raw `token_predictions`; `by_stage`, `by_case`, `by_length`, `by_stage_case`; `source_sha256`; `not_applicable` on empty denominators; no hidden `max_rows` truncation;
- `generate_sequence(...)`: one raw greedy full-vocabulary autoregressive attempt; `BOS`+encoded prefix; target/suffix never inserted; stop only at `EOS` or fixed `max_new_tokens`; raw `generated_token_ids`, `raw_generated_output`, `raw_output_text`, `raw_output_with_specials_text`, `completion_token_ids`, `terminated`, `stop_reason`, `attempts=1`; exact `sequence_completion_accuracy`; no retries/correction/masks/grammar; scoring afterward;
- `evaluate_generation(...)`: scores all prefix lengths `k=0..len-1`; splits **k=0** vs **k≥1**; `unfamiliar_prefix` = `not_applicable` when no k≥1 exists (**stage 1**); per-stage/case/length; EOS/termination;
- `evaluate_stage(...)`: stage-aware read-only; **stage 1 evaluates all 52 individual letters** (`split='train'`, memorization, `unfamiliar_prefix=not_applicable`, no disjoint single-letter held-out, no unfamiliar-prefix requirement); multi-letter stages use separate held-out + reject training overlap;
- `evaluate_foundational(...)`, `evaluate_checkpoint(...)`: separate held-out; optional `training_records` rejects leakage; strict read-only V2 `load` + `restore_model` + `tokenizer_from_state` + `ByteLevelTokenizer`; `weights_sha256`, `checkpoint_sha256`, schema/tokenizer; no save;
- `assert_no_training_overlap(...)`: rejects shared IDs, normalized text, family, template; preserves case; separate TRAIN/held-out; `split='sealed'` not read by this public development evaluator.

### Memorization vs generalization (no semantic-understanding claim)

Training examples are evaluated separately from held-out; `memorization_gap = heldout_next_token_accuracy − separate_training_next_token_accuracy` (`not_applicable` when no separate training result; not proof). Held-out **combinations and starting positions** not directly memorized test generalization **on this synthetic alphabet task only**; **unseen combinations do not prove semantic understanding**, nor that a substring was never seen elsewhere. No actual model-quality result is claimed. Unit tests verify mechanics on a real tiny native `LanguageModel`. **A passing test suite is not proof Mentra learned next-token prediction.**

## Progression gates

`progression_gate(result, stage, training_result=None, retention=None)` returns `thresholds_met`, reasons, metrics, `not_applicable`, `unfamiliar_prefix_applicable`, case results, `memorization_gap`, `memorization_gap_checked`, `retention_checked`, `retention_max_loss_increase`, `promotion=false`, `automatic_advancement=false`, `retention_checked` not inferred, `not_sufficient_for_checkpoint_acceptance=true`. **Measurable non-promoting** gate, **not** `record_decision`. `not_applicable` is neither passed nor failed. **Stage 1 does not require unfamiliar-prefix continuation.** Passing stage n does **not** prove readiness for n+1; **no auto advancement**; prior-stage + accepted retention, raw-output review, separate authorized checkpoint acceptance remain separate.

Recommended proposed thresholds (not measured success; existing Academy/F0 0.95 convention; EOS=1.0; gap 0.05; retention `RetentionPolicy.max_loss_increase=0.25`, `min_new_improvement=0`):

| Gate | Threshold |
|---|---:|
| exact next-token accuracy | `>=0.95` current stage |
| non-EOS next-token accuracy | `>=0.95` |
| held-out sequence completion (all prefixes incl k=0) | `>=0.95` |
| EOS/termination accuracy | `1.0` |
| unfamiliar-prefix sequence completion | `>=0.95` **or `not_applicable` at stage 1** |
| uppercase + lowercase separately | `>=0.95` |
| finite loss | required |
| memorization gap | `>= -0.05` when `training_result` supplied |
| previous-stage + accepted prior-skill retention | separate `max_loss_increase=0.25`, no regressions |
| independent acceptance | separate explicit authorized `record_decision`, parent=`accepted()`, immutable hashes; no auto advance |

## Candidate-to-candidate continuation (no accepted mutation)

`training/next_token.py`. `train_foundational(...)` (corrected; previously reloaded accepted every stage) + `continue_foundational_stage(ledger, dataset_dir, output, *, stage, previous_candidate=None, expected_previous_checkpoint_sha256=None, expected_previous_weights_sha256=None, previous_stage=None, total_steps=..., eval_every=..., batch_size=..., sequence_length=..., learning_rate=..., max_runtime_seconds=..., replay_percent=15, evaluate_retention=True, retention_evaluator=None, repository=None)`.

```text
verified accepted checkpoint
        v
Stage 1 candidate  (from accepted root)
        v
Stage 2 candidate  (from Stage 1 candidate; verified)
        v
Stage 3 candidate  (from Stage 2 candidate; verified)
        ...
        v
Stage 26 candidate (from Stage 25 candidate; verified)
```

**Safe chaining:**

- **Stage 1** parent = **verified accepted checkpoint** (`accepted()` + `load(expected_sha256=checkpoint_sha256)` + strict `restore_model` + `weights_sha256` match + foundation profile + tokenizer SHA); no previous candidate allowed; accepted root **immutable**.
- **Stage N≥2** parent = **immediately preceding stage N-1 candidate**, NOT accepted; `previous_candidate` required; `previous_stage` must equal `stage-1`; **cannot skip stages**; cannot pass accepted checkpoint as previous; **no silent fallback to accepted**; `previous_candidate != output`.
- **Hash verification before continuation:** previous candidate **checkpoint file SHA-256** equals required `expected_previous_checkpoint_sha256` (strict 64-hex); `load(expected_sha256=...)` strict V2 `mentra-native-v2` schema + `torch.load(weights_only=True)`; **weights SHA-256** equals required `expected_previous_weights_sha256`; `restore_model` re-derives `weights_digest` + validates strict tensors/tying/finite; frozen tokenizer SHA == accepted root; profile `foundation`. Missing/unreadable/corrupt candidate ⇒ **hard failure**. **Fail closed** on lineage/hash/dataset/checkpoint mismatch.
- **Explicit parent-child lineage:** `_verify_candidate_lineage` checks previous `lesson_id` == `V2/foundational-next-token/stage-(N-1:02d)`, parent non-null, profile/tokenizer match, `_verify_parent_artifact` re-loads the recorded parent artifact + verifies `file_sha256(parent)==parent.sha256` + `parent.weights_sha256` + `child.initial_weights_sha256==parent.weights_sha256`, and for stage-2 verifies the stage-1 candidate's parent **is the verified accepted root**. `origin['parent']` = `{sha256, weights_sha256, lesson_id, path}` recorded in child; native `train` `restore_model(origin)`; `_continuation['config']==asdict(cfg)`.
- **Fresh optimizer per new lesson:** native `train(..., _continuation=origin)` creates a **fresh AdamW**; `_continuation` ≠ `resume_from`; `optimizer_reset_at_lesson=true`; not silent reset/scratch; no accepted-weight change. Exact same-run recovery (`resume_from`, restored optimizer/RNG) is a separate operation not used here.
- **Lesson ids:** `V2/foundational-next-token/stage-NN`, distinct per stage; no `record_decision`.
- **Isolated retained candidates:** `output` must not exist; candidate written isolated; native immutable `save`; `run.json`; cannot overlap accepted checkpoint/ledger; previous results preserved; **not promoted**.
- **Dataset integrity:** `make_foundational_curriculum()` rebuilt; strict equality `disk == in-memory`; `validate_documents`; fail closed on mismatch; `answer_masked=false`, `answer_prefix=""`, `profile=foundation`, `stages=('letters',)`, `seed=42`, `allow_new_sources_with_frozen_tokenizer`, round-trip check; tokenizer payload unchanged; no exam data teaching.
- **Accepted immutability:** accepted checkpoint SHA + accepted-ledger bytes + `accepted()['digest']` snapshotted before and re-checked after; `accepted_checkpoint_unchanged`, `accepted_ledger_unchanged`; **never writes accepted checkpoint/ledger; never `record_decision`; no promotion.**

### Replay (15% previous-lesson rehearsal)

`replay_percent=15` enforced; native `train` replays 15% previous-lesson TRAIN tokens. Replay pool = accepted prior-lesson **TRAIN** ids **+ previous foundational stage<N TRAIN** ids (`foundational-train-s01..s(N-1)`, incl. previous foundational when available); **excludes current stage**; **excludes all development/held-out**; **excludes retention**; **no exam/failure data as corrective teaching**; replay source `split=='train'` + no normalized-text leakage into held-out; `_accepted_sources` resolves every accepted receipt + verifies SHA; cannot silently drop rehearsal. `replay_ids` recorded.

### Retention (re-evaluate previous stages after each new stage)

After stage N candidate, `_evaluate_prior_stages` re-evaluates **every earlier stage 1..N-1** read-only (`evaluate_next_token`; `load`+`restore_model`; no writes) comparing **parent (before)** vs **child (after)** loss on **unchanged** earlier-stage data (stage-1 individual letters; multi-letter stage held-out where available): `loss_change`, `max_loss_increase=0.25`, `retained`, `not_promotion`. Retention data `split='development'` or trained-letter memorization; **never trained/replayed**; `retention_ids` = accepted old development + previous foundational held-out `split='development'`; separate from training/replay; retention evidence informs **separate** review; `retention_checked` not auto-promoted; `progression_gate` retention separate; native `retention_ids` recorded. Injectable `retention_evaluator`. Not automatic advancement; **not accepted promotion**; `record_decision` not called; accepted checkpoint/ledger unchanged.

## Later first training experiment — EXACT COMMAND, NOT EXECUTED

**Requires separate explicit user approval. Not run for this task. No training now.** Run from repository root, with `output/foundational-next-token-stage-01` absent; accepted-source rehearsal must be resolvable. **Stage 1 only; `total_steps=1` minimal, not convergence; no auto progression; no promotion; no accepted ledger change.** Creates only isolated candidate output. Evaluate afterwards read-only; do not feed exam failures into teaching. Windows PowerShell:

```powershell
python -c "from mentra.training.next_token import train_foundational; print(train_foundational(r'output/academy/ledger', r'datasets/curricula/foundational_next_token', r'output/foundational-next-token-stage-01', stage=1, total_steps=1, eval_every=1, batch_size=1, sequence_length=32, learning_rate=3e-4, max_runtime_seconds=600.0, replay_percent=15))"
```

**Stage N≥2 (not executed; requires separate approval + verified previous candidate):** call `continue_foundational_stage(..., stage=N, previous_candidate=r'output\...\stage-(N-1)', expected_previous_checkpoint_sha256='<sha>', expected_previous_weights_sha256='<sha>', previous_stage=N-1, replay_percent=15, ...)`, fresh isolated output, no accepted fallback, no promotion.

Separately regenerate readable data without model/training if needed:

```powershell
python -c "from mentra.data.next_token import write_foundational_curriculum; write_foundational_curriculum(r'datasets/curricula/foundational_next_token')"
```

**No command in this task has been executed. No claim of retention, memorization resistance, accepted skill, or model-learning achievement.**
