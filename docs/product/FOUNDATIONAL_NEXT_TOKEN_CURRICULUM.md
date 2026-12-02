# Foundational next-token curriculum

## Scope and current implementation (source-verified)

This is **Mentra V2 infrastructure**, not a new student, tokenizer, architecture, training run, or accepted skill. It precedes structured knowledge acquisition. **No training, experiment, weight update, checkpoint promotion, or accepted-ledger change is performed by this implementation.**

Current accepted truth is read at runtime from `output/academy/ledger/accepted.json` and verified by `mentra.curriculum.planner.accepted()`. The canonical current-checkpoint note is `docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`. The existing accepted V2 `mentra-native-v2`, `foundation`, frozen **4,096-token ByteBPE**, tied-head `LanguageModel`, `weights_sha256`, `checkpoint_sha256`, `torch.load(..., weights_only=True)`, strict `restore_model`, immutable `save`, and `record_decision` are reused. No old archived checkpoint is silently substituted. `ByteLevelTokenizer` changes **encoding only**: it wraps the same frozen tokenizer payload and bypasses BPE merges; it does not case-fold or change token IDs/specials.

### Existing capability found before changes

- `src/mentra/modeling/language.py`: `LanguageModel.forward` is causal (`F.scaled_dot_product_attention(..., is_causal=True)`, causal mask), returns `[batch, sequence, vocab]` logits, computes `F.cross_entropy(..., ignore_index=0)`, ignores **PAD=0**, and preserves output units. `model.eval()`/`no_grad` evaluation restores model state.
- `src/mentra/tokenization/bpe.py`: `PAD=0`, `BOS=1`, `EOS=2`, `DOCSEP=3`, `BYTE_OFFSET=4`; UTF-8 byte fallback; frozen `ByteBPE`. `src/mentra/tokenization/byte_level.py`: existing `ByteLevelTokenizer` raw-byte wrapper. **No new tokenizer.**
- `src/mentra/data/documents.py`: `windows()` already builds `[BOS, ...]`, applies `x=ids[:-1]`, `y=ids[1:]`, pads targets with PAD, and never packs across documents. `answer_windows()` is a separate answer-masked dialogue path and is **not** used by this curriculum. `answer_masked=false`. The shared document validator's duplicate check no longer case-folds; **uppercase and lowercase are distinct**.
- `src/mentra/training/language.py`: `LanguageOptions`, `train`, `answer_masked`, `replay_percent=15`, seed `42`, `foundation`, existing `ByteBPE`; native backpropagation/AdamW; same-frozen-tokenizer new sources; `windows()`; development `next_token_metrics`; immutable checkpoint `save`; exact-resume vs new-lesson distinction. This task adds only `answer_masked=false` letter-level tokenizer compatibility and a stage filter entry point; no optimizer or model rewrite.
- `src/mentra/evaluation/language.py`: `next_token_metrics`, `assess`, `sample`; `src/mentra/inference/language.py`: native `sample`. **Limitation/gap:** those general-purpose tools report loss not this stage matrix, `sample` applies UTF-8 continuation masking, and not all raw per-token/EOS metrics are grouped. This curriculum's evaluation does not reuse `sample` and applies **no grammar constraints**.
- `src/mentra/training/continuation.py`: existing accepted `_continuation`, replay/retention, `record_decision`. **Not called automatically by new evaluation.** `continue_lesson` can promote on a separate later explicit run; the safe later command below instead calls native `train` directly with isolated output and no ledger writes.
- `src/mentra/artifacts/checkpoints.py` + `src/mentra/artifacts/language.py` + `src/mentra/curriculum/planner.py`: existing safe checkpoint loading/lineage/hashes/accepted validation; no accepted artifacts touched.

**Existing next-token capability:** genuine causal next-token training/evaluation already exists. **Gaps addressed:** no progressive length-1→26 uppercase/lowercase letter-only dataset; no held-out stage matrix; no raw all-prefix autoregressive report; no explicit non-promoting progression gate; default tokenizer can use BPE merges; answer-masked dialogue is separate. Structured knowledge acquisition is not started.

## Progressive curriculum

`mentra.data.next_token.make_foundational_curriculum()` deterministically constructs **52 training + 52 held-out documents** (seed `42`, schema `mentra-foundational-next-token-v1`, `CC0-1.0`, explicit original provenance, `approved=true`, no external data). It is pure; file output requires explicit `write_foundational_curriculum(directory)`. `answer_prefix=""`, `answer_masked=false`, `answer_masked` not hiding context. Bare ASCII letters only; no instruction prompt, arrow, `DOCSEP`, `BOS`, `EOS`, answer field, hardcoded output, or raw `.txt`. Simple readable JSONL is used.

Generated isolated artifacts (not accepted artifacts):

- `datasets/curricula/foundational_next_token/train.jsonl`
- `datasets/curricula/foundational_next_token/heldout.jsonl`
- `datasets/curricula/foundational_next_token/curriculum.json`

`stage` remains native `letters`; **`curriculum_stage` = sequence length**. `case` is `uppercase`/`lowercase`. Native document IDs/families/template families and hashes are strict; disjoint held-out IDs/families/templates and no normalized-text overlap are enforced. Training order is stage 1→26; each stage has uppercase then lowercase. **Advancement is not automatic.**

| Stage | Length | Uppercase training | Lowercase training | Example held-out kind |
|---:|---:|---|---|---|
| 1 | 1 | `A` | `a` | separate `Z`/`z`, not exact training document |
| 2 | 2 | `AB` | `ab` | one-position rotation `BA`/`ba` |
| 3 | 3 | `ABC` | `abc` | `BCA`/`bca` |
| … | … | next prefix letter added | next prefix letter added | separate novel rotation |
| n | n | `ABCDEFGHIJKLMNOPQRSTUVWXYZ[:n]` | `abcdefghijklmnopqrstuvwxyz[:n]` | separate rotation |
| 26 | 26 | `ABCDEFGHIJKLMNOPQRSTUVWXYZ` | `abcdefghijklmnopqrstuvwxyz` | `BCDEFGHIJKLMNOPQRSTUVWXYZA` / `bcdefghijklmnopqrstuvwxyza` |

The generated `curriculum.json` contains every stage. `A` and `a`, `AB` and `ab`, and all other case pairs remain distinct; no case folding is applied to tokens or held-out separation. Stage 1 `A`/`a` + `BOS` + `EOS` does **not** establish general continuation ability.

## Genuine autoregressive next-token objective (not copying)

For a raw sequence `ABC`, with `A`, `B`, `C`, `EOS`, `BOS`, `PAD`, `DOCSEP` represented by actual token IDs, the existing mechanism is:

```text
tokens x = [BOS, A, B, C]
targets y = [A, B, C, EOS]
```

Explicitly:

```text
BOS   -> A
A     -> B
AB    -> C
ABC   -> EOS
```

Targets are shifted by one **within each document**. There is no separate `"ABC" -> "ABC"` identity/copy answer task, no instruction wrapper, no answer-only default, and no hardcoded inference output. PAD is context padding only where a row ends; PAD targets are ignored. `DOCSEP` is **not inserted** and no window crosses `EOS`/document boundaries. No manual `DOCSEP`. Uppercase/lowercase token IDs are preserved. `ByteLevelTokenizer` raw letters are used for this curriculum while checkpoint tokenizer payload/SHA remains frozen; no silent fallback to BPE merges.

A single-letter document `A` produces `BOS -> A` and `A -> EOS` as two shifted targets in one independent BOS/EOS row (padded as needed by existing `windows`); it teaches first-token prediction and termination, **not** proof of general continuation. A single letter `a` is distinct from `A`.

## Read-only evaluation

New `src/mentra/evaluation/next_token.py`; non-promoting gate `src/mentra/evaluation/progression.py`.

- `evaluate_next_token(model, tokenizer, records, split=..., windows_length=...)`: real `LanguageModel`, no gradients, no sampling for scoring; model `eval`, previous `model.training` restored; no weight writes. **Exact next-token accuracy** = correct `argmax(logits)==target` on every non-PAD shifted target; `non_eos_next_token_accuracy`; `eos_accuracy`; `loss` + `perplexity`, token-weighted with `ignore_index=PAD`; raw `token_predictions` (`document_id`, window/position, `context_token_ids`, `input_token_id`, `target_token_id`, `predicted_token_id`, target/predicted token, correct, stage/case/length); `by_stage`, `by_case`, `by_length`, `by_stage_case`; `source_sha256`. No hidden `max_rows` truncation.
- `generate_sequence(...)`: one raw greedy full-vocabulary autoregressive attempt. Prompt has `BOS` + encoded **unfamiliar** prefix; target/suffix is never inserted. Stop only at `EOS` or fixed `max_new_tokens` (default `len(expected)+1`). **No retries, answer correction, output masking, grammar constraints, UTF-8 repair, hardcoded expected output, another model, or teacher.** Raw `generated_token_ids`, `raw_generated_output`, `raw_output_text`, `raw_output_with_specials_text`, `completion_token_ids`, `terminated`, `stop_reason`, `attempts=1`, and exact `sequence_completion_accuracy` are returned; scoring compares untouched output to expected IDs afterward. `evaluate_generation` scores all prefix lengths `k=0..len-1`, separate held-out documents, and reports `unfamiliar_prefix` (`k>=1`), per-stage/case/length, EOS/termination.
- `evaluate_foundational(...)`: combines shifted next-token + raw generation on **separate held-out** records; optional `training_records` rejects leakage. Held-out rotations test unfamiliar combinations/starting positions; novel data is not proof a string/substring was never seen elsewhere, and memorization vs generalization is measured separately rather than inferred from loss.
- `evaluate_checkpoint(checkpoint, records, expected_sha256=..., ...)`: read-only strict V2 `load`, `restore_model`, `tokenizer_from_state`, `ByteLevelTokenizer`; `weights_sha256`, `checkpoint_sha256`, schema/tokenizer; no save, ledger, or inference-time correction.
- `assert_no_training_overlap(...)`: rejects shared IDs, normalized text, family, template; preserves case; separate TRAIN/held-out. `split='sealed'` documents are not read by this public development evaluator; no claim of protected external examination.

No actual model-quality result is claimed. Unit tests verify mechanics on a real tiny native `LanguageModel`, not learned Mentra capability. **A passing test suite is not proof Mentra learned next-token prediction.**

## Progression gates

`progression_gate(result, stage, training_result=None)` returns `thresholds_met`, reasons, metrics, `promotion=false`, `automatic_advancement=false`, `retention_checked=false`, `not_sufficient_for_checkpoint_acceptance=true`. It is a measurable **non-promoting** gate, not `record_decision`. Passing stage n does **not** prove readiness for n+1.

Recommended proposed thresholds (not measured success):

| Gate | Recommended threshold | Justification |
|---|---:|---|
| exact next-token accuracy | `>=0.95` at current stage | existing Academy/K0 proposed 0.95; stricter than loss alone |
| non-EOS next-token accuracy | `>=0.95` | ordinary letter prediction separate from termination |
| held-out sequence completion, all prefixes incl. k=0 | `>=0.95` | tests autoregressive generation, not only teacher forcing |
| EOS/termination accuracy | `1.0` | existing F0 termination and staged-byte EOS convention |
| unfamiliar-prefix sequence completion | `>=0.95` | `k>=1`, novel held-out combinations/starting positions; not just k=0/full-example memorization |
| uppercase + lowercase separately | `>=0.95` | preserve case; no hidden aggregate hiding one case |
| finite loss | required | no NaN/Inf |
| memorization gap | held-out − separate training accuracy `>= -0.05` when `training_result` supplied | 0.95 held-out companion; **not** proof from low train loss |
| previous-stage + accepted prior-skill retention | separate `RetentionPolicy.max_loss_increase=0.25`, `min_new_improvement=0`, no regressions; `retention_checked` remains false here | existing V2 accepted policy; must compare eligible unchanged before/after data |
| independent acceptance | separate explicit authorized `record_decision`, parent=accepted(), immutable hashes, no auto advance | no infrastructure-only claim |

Per-stage and per-case raw outputs remain available; no aggregate hides failures. **Stage-wise schedule:** train stage n on separate train docs, evaluate separate held-out stage n + unfamiliar prefixes + uppercase/lowercase + EOS, inspect raw outputs and memorization, re-evaluate earlier stages + accepted retention, and only then consider next stage. Stage 26 requires same evidence. No claim that stage 1 implies stage 26. No automatic knowledge acquisition afterward.

## Reusable training semantics for a later experiment

Existing `LanguageOptions(answer_masked=false, profile='foundation', seed=42, replay_percent=15, stages=('letters',), ...)`, `windows`, `train(..., _continuation=origin)`, and `training/next_token.py:train_foundational` are used. New lesson uses **accepted V2 weights**, not silent reset/scratch replacement; fresh output; `origin` includes verified parent; `replay_ids` previous train + `retention_ids` previous development; **15% previous-lesson rehearsal**; existing optimizer reset at new lesson behavior. `answer_masked=false`; no changed architecture/tokenizer; no exam/development teaching. `answer_prefix=""`. No model-weight writes by evaluation. No accepted promotion.

`train_foundational(...)` is a thin safe adapter: validates accepted checkpoint + ledger, strict dataset equality, accepted source rehearsal, frozen tokenizer, fresh output, then calls `train`; verifies accepted checkpoint/ledger unchanged; returns `candidate_only`, `promotion=false`. It **does not** call `record_decision`, invoke evaluation-based advancement, or train on import. No `continue_lesson` auto-promotion. No accepted files are changed.

## Later first training experiment — EXACT COMMAND, NOT EXECUTED

**Requires separate explicit user approval. Not run for this task. No training now.** Run from repository root, with `output/foundational-next-token-stage-01` absent; later accepted-source rehearsal must be resolvable. First stage is stage 1; no automatic progression. `total_steps=1` is the minimal later command, not a claim of convergence. It creates only isolated candidate output, not accepted weights; no ledger changes/promotion. Evaluate afterwards read-only; do not feed exam failures into teaching. Windows PowerShell:

```powershell
python -c "from mentra.training.next_token import train_foundational; print(train_foundational(r'output/academy/ledger', r'datasets/curricula/foundational_next_token', r'output/foundational-next-token-stage-01', stage=1, total_steps=1, eval_every=1, batch_size=1, sequence_length=32, learning_rate=3e-4, max_runtime_seconds=600.0, replay_percent=15))"
```

Separately regenerate readable data without model/training if needed:

```powershell
python -c "from mentra.data.next_token import write_foundational_curriculum; write_foundational_curriculum(r'datasets/curricula/foundational_next_token')"
```

**No command in this task has been executed. No claim of retention, memorization resistance, accepted skill, or model-learning achievement.**
