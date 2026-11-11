# Mentra native causal-skill attention — exploratory development record

**Date:** 2026-11-12. **Status:** exploratory native `MentraLM` development; only the opt-in architecture and backward-compatibility tests are candidates for integration. **No official weights were promoted, and no lifelong-learning or useful-transfer breakthrough was shown.** Existing repeatedly inspected development seeds 722 and 723; no protected/sealed seed or fresh unseen final benchmark was evaluated in the new experiment.

## Hypothesis and model

The existing per-skill adapter is a position-wise residual MLP after each native causal Transformer block; a small trainable vocabulary readout allows output adaptation, but the first actor-identity skill was unstable (previous reported validation accuracy after 350 updates: 18.1% seed 722, 69.4% seed 723). This limits any next-skill transfer experiment because the prerequisite skill has not qualified. The native Transformer is frozen and remains byte-compatible with existing checkpoints.

Proposed **optional** per-skill causal contextual correction: project each block's token features to `q,k,v` in a learned low-rank `r=8` subspace, apply PyTorch's strictly causal scaled-dot-product attention, then zero-initialized project back to the model's hidden width. Add this to the existing residual adapter, leaving original model, tokenization, old neural heads and their adapters frozen. At zero initialization the new pathway contributes exactly zero logits. A new checkpoint schema `mentra-modular-continual-v3` records the attention rank; **v1/v2 restore with rank 0 and identical outputs**. Default attention rank remains 0 unless explicitly enabled.

Development model: exact original `MentraLM` implementation, 2 blocks, 4 heads, `d_model=48`, context=88, UTF-8 bytes. Source LM trained for **500 x 24** train-only unsupervised minibatches on active/passive English-generated role sentences. One skill receives 504 labeled training sentences, 72 disjoint validation sentences and 144 distinct previously exposed test sentences; the **new attention studies use only train/validation**. Actor and recipient target labels are supplied by the synthetic grammar. Each skill uses AdamW LR .015, batch 16, no weight decay, max 700 updates. The mastery gate requires **>=90% free-running validation exact-match on two consecutive 50-step checks**, not teacher-forced token accuracy. Source training cost is the same for all arms and must be charged.

The per-skill parameter count is *exactly matched*: causal residual adapter rank 8 + attention rank 8 + readout rank 32 = **14,336** trainable values for the first skill; plain residual adapter rank 24 + readout rank 32 = **14,336**. The previous 12,800-param plain rank-16 baseline and 11,264-param rank-8 baseline were also observed, but the 14,336-param control is more appropriate to isolate the contextual inductive bias.

## Result A: first actor skill learnability (existing development seeds)

| Dev seed | Causal attention rank8, 14,336 values | Plain residual rank24, 14,336 values |
|---|---|---|
| 722 | **67/72 = 93.1%**, qualified after **300 updates** | **51/72 = 70.8%**, still unqualified after **700 updates** |
| 723 | **71/72 = 98.6%**, qualified after **300 updates** | **57/72 = 79.2%**, still unqualified after **700 updates** |

The causal path reaches the locked 90% validation gate earlier than a parameter-matched plain residual adapter on these **two exposed development seeds**. A separate earlier pilot with slightly different constructor/initialization ordering produced 71/72 after 300 on 722 and 72/72 after 400 on 723; prefer the fully integrated protocol above, not cherry-picked pilot scores. This is a useful signal about contextual learnability, **not independent replication** or ability to understand novel words/mechanisms.

## Result B: second recipient skill and retention

The first actor adapter was qualified and frozen. The newly initialized recipient adapter was trained from the identical retained actor model with **reuse** (learned positive sigmoid gates into frozen actor features) and **no-reuse** (same old+new portfolio, but gate path disabled). The prior native weights and old actor adapter were identical across arms.

| Dev seed | Old actor val | Recipient with reuse | Recipient without reuse |
|---|---|---|---|
| 722 | 67/72 at 300 steps (qualified) | **60/72 = 83.3%**, failed after 700 steps | **69/72 = 95.8%**, qualified after 250 steps |
| 723 | 71/72 at 300 steps (qualified) | **68/72 = 94.4%**, qualified after 250 steps | **72/72 = 100%**, qualified after 400 steps |

**Transfer is mixed.** Reuse helps sample/update efficiency in seed 723 but strongly hurts in seed 722. Do not call the architecture a net transfer win. Both arms verified **exact prior actor parameters and logits unchanged** after new-task optimizer steps; this is **structural** retention, not true shared-weight plasticity. Each recipient adapter has 14,337 parameters including one reuse gate.

Important: actor and recipient tasks in this development protocol used different labels on some of the **same underlying sentences**. Earlier *actor-labelled* examples were not replayed during recipient training, but the raw sentence corpus overlaps. Consequently this protocol alone does **NOT** prove the stronger no-old-example-replay condition; a future locked disjoint-input task sequence is required. The official original V0.3 checkpoint binary is not available in the repository; this experiment used newly trained source weights. No new official student weights exist from these runs.

## Validated engineering gates

- **31/31 local CPU tests pass** in the local original-source directory using PyTorch 2.10.0+cpu: 22 previous tests plus 9 new attention/compatibility/parameter-count tests.
- v1/v2 checkpoint restore preserves old outputs and has zero new attention parameters; v3 attention model export/restore matches logits exactly and resume inherits attention rank.
- Attention path respects causality (future token never influences preceding logits), receives real gradients and changes only current skill's neural parameters. Native source, previous skills and previous outputs stay unchanged.
- New attention controls are strictly **opt-in** with `--attention-rank 8`. Old default (`0`) and old checkpoint behavior are preserved. Research architecture is not an official model weight promotion.

## Reproduce and next gate

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.control_parameter_matched_dev --seeds 722 723 --output artifacts/param_matched_dev.json
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_causal_transfer_dev --seeds 722 723 --output artifacts/causal_transfer_dev.json
```

The experiment explores already-visible development seeds; it is not a fresh validation suite. **Next:** change the data design to make successive skill *input examples* disjoint, compare explicitly signed/neutral reuse gates with no-reuse under matched total cost, repeat with new model initializations, and test unfamiliar lexical/syntax/rule-family shifts with validation-locked protocols. Only after retention AND decreasing full acquisition costs pass can we seal an independent final test.
