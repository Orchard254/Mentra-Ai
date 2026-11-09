# Mentra V14 — first native neural concept-reuse bridge: prospective protocol

**2026-11-09.** Additive research in draft PR #26. Source learning and target adaptation run on the **original `mentra/model.py` `MentraLM`** PyTorch architecture, reproduced locally with its exact Git blob. This does **not** certify Foundation V1 or show general language semantics.

## Question and controls

Can a CPU-trained native MentraLM acquire a small Boolean source skill and supply a useful frozen representation when neural adapters learn new related skills, without replaying old target labels? Does the *explicit* learned-concept probability improve beyond that representation alone, and does this beat a random untrained backbone at equal target-label and adapter-step budgets?

The three target arms use exactly the same native config and 594-parameter adapter architecture, the same target examples and optimizer steps, and identical adapter initial weights for each skill:

1. `reuse_concept_channel`: trained/frozen native MentraLM final normalized feature + learned source probability + six observable raw bits + explicit task ID.
2. `masked_concept_channel`: **same trained/frozen native backbone**, but constant 0.5 replaces source-probability channel; direct probe of whether the explicit concept scalar adds anything.
3. `scratch_random_backbone`: same original initialization before source training, frozen without learning source; random native features + constant scalar + identical six raw bits and task ID. Its source pretraining cost is **zero**; compare cumulative as well as marginal resources, not just heldout success.

A fourth `shared_naive` control uses one continually updated 594-parameter task-ID-conditioned head on the trained native backbone and no replay, so earlier-task forgetting can be measured. It has **one head rather than three**, so it does not have the same storage capacity as the isolated adapter arms.

## Data and training constraints

- Six observable binary input properties; input token sequence has the six raw feature values and a query token. Source: OR(bit0,bit1); targets in sequence: source XOR bit2, source AND bit3, source OR bit4. These are **engineered relationships**, not learned language meanings.
- Native `MentraLM`: vocab32, context8, 1 transformer layer, 2 heads, d_model24, dropout0, **8,232 unique parameters**. CPU only, PyTorch 2.10.0+cpu locally, threads2. The actual native forward and tied output head are trained with AdamW; the resulting native model is frozen, while target heads update independently.
- Five *reserved public* evaluation seeds: **31601,31602,31603,31604,31605**. Development seeds **31501–31503** were used to correct a failed first XOR-pretraining configuration (poor source learning), change source to OR, tune learning rate and preserve raw features/task IDs. Their results are exploratory and never counted in the final pass.
- Per seed source has 48 labeled states, 16 disjoint heldout states, and **80 steps ×32 =2,560 source-label presentations**. Then 3 target skills receive **24 distinct labeled states each** (train examples for different skills may share *input states*, but their target labels are different), with the **same 16 heldout states never used for any source or target learning**. Each head receives **180 optimizer steps ×16=2,880 target presentations**; there is no checkpoint selection using test answers.
- Three isolated adapters consume **8,640 target presentations** and 540 target-head optimizer steps per seed, plus 2,560 source presentations and 80 source steps for the two pretrained arms. The random-backbone control incurs no source training but starts with an equally sized pretrained-capable *architecture*. The shared-head control uses the same source training once and 540 head steps. Sources/target examples are **not reused as replay** while training later skills.
- Equal target training budget, NOT matched total cumulative training data/compute. Counting the source's data and 8,232 parameters is mandatory. Frozen structural isolation is not proof of anti-forgetting under shared updated neural weights. No claim of reduced marginal training steps: all arms have the same fixed budget.

## Preregistered outcome gates

- **Integrity:** five of five frozen-source hashes unchanged after downstream training; all previous task-head hashes unchanged after later heads are learned; no old target-label replay; source/target heldout partition disjoint; native model forward path verified; no full repository CI asserted.
- **Source acquisition:** ≥4/5 runs achieve **16/16 heldout source predictions**. Failing this precludes a positive concept-transfer claim.
- **Frozen representation forward-transfer target:** on XOR target, reuse arm is strictly more correct than scratch on ≥4/5 paired seeds (ties are not wins); report exact paired counts, and *if unmet*, record the gate as failed without retuning.
- **Explicit concept-channel contribution:** compare reuse vs masked target accuracy for every seed and task; do **not** claim explicit concept reuse if outcomes are equal. A trained frozen backbone and a useful injected concept scalar are distinct hypotheses.
- **Retention:** report every previously learned target's score after each new target, and all frozen/head hash checks. The naive shared-head arm is an illustrative forgetting control, not a parameter-matched head-capacity comparison.
- **Cost:** report source and marginal label presentations, optimizer steps, model/head parameter count and target-correct/total; do not conflate fixed 180-step training with earlier mastery or lower acquisition cost.

**Negative outcomes (no concealment):** pretrained backbone losing earlier skills, failing an unseen source input, equal/better scratch accuracy, redundant explicit concept signal, shallow generalization, or a shared-head collapse all remain evidence. No sealed hidden benchmark. No real text meaning, no 5-skill/2-family neural retention certification.

## Locked sources (development-tested bytes)

| File | Git blob SHA-1 | UTF-8 SHA-256 |
|---|---|---|
| Original `mentra/model.py` (unchanged in PR) | `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed` | `64bac9eab0edd8e9dcb6005a4b57667a7e685d96bd4fdd8398e87b0e24553410` |
| `mentra/neural_concept_bridge.py` | `7d2082dd7660aa1275960b69fd4798e6b71ba518` | `f0ff0f52b2996317a7a7125a5fe49e8015240c0d22609ba82507a8e7de32f913` |
| `mentra/neural_concept_bridge_study.py` | `3b493db94ba370e629bc801de69f175ad3180232` | `1a53952223d412c9043645f2050e6dddfb6945d1f1c981a0bebaee5d6039d171` |
| `tests/test_neural_concept_bridge.py` | `150eb1ecdb6ec19ab4e01ff309911a20aab7ee79` | `7c5481ef903e138d0b163eb125c2c95a4bdb0103da0fffec42e6258f518da86b` |

Before fresh seeds: isolated `PYTHONPATH=. OMP_NUM_THREADS=2 python -m unittest discover -s tests -p 'test_*.py' -q` returned **193/193 pass** (15 new native+178 previous research); native original model Git blob verified. Must commit new source/test files and this protocol **before any reserved fresh run**. No post-fresh tuning of code or gates. Old Foundation thresholds, checkpoints and adjudications remain untouched.

## Fresh command

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.neural_concept_bridge_study --phase fresh --output docs/research/NATIVE_NEURAL_CONCEPT_BRIDGE_V14_FRESH_RESULTS_2026-11-09.json
```
