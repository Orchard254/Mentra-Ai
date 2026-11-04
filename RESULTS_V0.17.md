# Mentra V0.17 — Tiny four-role learnability / overfit sanity check

**Outcome: PASSED the in-sample fit criterion.** **Research-only.** Neither a new independent generalization result nor a model release. Official stable student remains V0.3. No checkpoints were saved.

## Scientific question

Before further curriculum or gradient-interference experiments, can the existing 254,592-parameter byte-level student fit all four conditional questions (first actor, last actor, first action, last action) on a *deliberately tiny, fixed* corpus at all? This isolates a basic learnability/decoding failure from the more complex retention and structural-transfer problems documented in V0.12–V0.16.

## Protocol (frozen before training)

- Immutable training protocol: `BENCHMARK_V0.17_LEARNABILITY_PROTOCOL.json`, committed on the research branch **before the run**, commit `ec404ce2ae31ced33dcaeee33b14adce4b380c83`; protocol internal SHA-256 `586502040277dfbe3f1291f7159e503ff54b2c93bb980c5443ca8917adc42516`.
- Exact starting checkpoint: `checkpoints/seed1012/mentra-v0.10-contrastive.pt`, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`, verified unchanged after the experiment.
- Two deliberately chosen pairs of five-letter synthetic actors and actions, each with both original and counterfactual reversed event order; fixed format `{a1}:{b1}; {a2}:{b2}.` creates **four distinct sentences**, with four different questions each, **16 answer-supervised examples** total.
- All answer byte sequences fit in the existing 64-byte context window. The existing `qa_batch` masks prompt bytes and supervises the five answer characters plus the terminating newline.
- CPU, PyTorch AdamW, full fixed batch of 16 questions (no sampling/rehearsal), learning rate **0.001**, gradient norm clipping **1.0**, run seed **1717**, limit **400 steps**, greedy and teacher-forced evaluation every **20 steps**. Stop after full four-out-of-four sentence mastery at **two consecutive checkpoints**.
- No held-out validation/test split is used, no old-skill retention required in this *deliberately overfitting* test; no model weights saved. The 400-step maximum is a ceiling, not a pretext to spend it all.

## Measured result

| Update | Teacher-forced target bytes | Greedy exact QAs | Four-question complete sentences | Answer-byte loss |
|---:|---:|---:|---:|---:|
| 0 (source) | 88/96 (91.67%) | 8/16 (50%) | **0/4** | 0.4052902 |
| 20 | 96/96 (100%) | 16/16 (100%) | **4/4** | 0.0020418 |
| 40 | 96/96 (100%) | 16/16 (100%) | **4/4** | 0.0002546 |

Training portion lasted **0.98 seconds** of wall clock on CPU (setup/import and testing excluded). The run stopped at **40/400** planned maximum updates because the frozen mastery rule was satisfied. Raw machine-readable steps are in `benchmarks/v0.17_tiny_learnability.json`.

## What the result does and does not say

**Verified:** The original model, existing answer-only cross-entropy objective, and greedy answer decoder can jointly fit these 16 related questions and preserve exact answers at two consecutive checks. Training failure on a large structural-transfer curriculum therefore cannot be attributed to an absolute inability to fit **this very small fixed task**. The baseline already knew eight individual question answers, but zero entire sentences; the test still required learning the remaining responses.

**Not demonstrated:** Abstract first/last reasoning, rule transfer to unseen words, unseen sentence formats or independent examples, old-skill retention, or teacher-guided training superiority. It is possible for a model to memorize all 16 QA examples without inferring any reusable rule. A model's ability to fit tiny examples does not rule out capacity or objective limitations when scaling to harder tasks.

**Important lesson:** Teacher-forced accuracy started high (91.67%) while greedy exact whole-sentence accuracy was zero. Always measure fully generated answers; token-level metrics alone overstate practical skill.

## Next decision

- **Do not add architectural complexity yet.** Build one tightly controlled out-of-sample recombination/format probe with a separately frozen protocol and protected test set. A useful next check is to train on the same four sentences and ask about *untrained pairings of seen names/actions* and then unfamiliar short delimiters, without using those answers for checkpoint selection.
- Consider low-cost small-then-growing complexity milestones with explicit old-skill retention instead of immediately returning to large synthetic curricula.
- No new student promotion, no GPU, no checkpoint Library archive. Source code, small JSON records, protocol and findings should live in GitHub.

## Reproduction

From the verified V0.10 external archive restored into a matching repository checkout:

```bash
python -m pytest -q tests/test_learnability_v017.py
python -m mentra.learnability_v017 --protocol BENCHMARK_V0.17_LEARNABILITY_PROTOCOL.json --output benchmarks/v0.17_repeat.json
```

The original report path is excluded from overwrite. This study reports one run on one research checkpoint, not a distribution across seeds.
