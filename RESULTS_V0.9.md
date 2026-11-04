# Mentra V0.9 — Two-event conditional extraction: first versus last

**Decision: research only. Do not promote any V0.9 checkpoint as the official language model.**

## Research question

In V0.8, a 254,592-parameter byte-level Transformer improved when taught combinations of familiar structural components. V0.9 asks a harder question: can that student learn a **new operation**, identifying the **first versus last actor/action** when *two different events* appear in one sentence?

Every event sentence is paired with four explicit questions:

- `Who first?` → first actor
- `Who last?` → second actor
- `Action first?` → first action
- `Action last?` → second action

Distinct actors and actions make the four answers distinct by role. Held-out examples include the **same two events in swapped order**, so memorizing which word tends to appear as first cannot pass. We report **all-four-correct per sentence** as a stricter outcome, not only per-question accuracy.

This is still a tiny synthetic symbol-position task; success would not imply human-like temporal reasoning.

## Protocol and leakage safeguards

- Architecture unchanged: original 254,592-parameter Transformer, 64-byte context, UTF-8 byte tokenizer, CPU only.
- Two independent starts: V0.8 component-diverse research checkpoint from seed 808 for V0.9 seed 910, and from seed 809 for seed 911. Both source checkpoint hashes matched the V0.8 published values.
- Vocabulary: three/four-character symbols from `abcdefghi`. V0.9 excludes the generated V0.5 copying vocabulary, V0.6 and V0.7 vocabulary, and V0.8 seeds 808 **and** 809. Training, validation and test vocabularies are disjoint; the two V0.9 final-test vocabulary sets have zero exact-word overlap.
- Each run: 160 actors and 160 actions allocated to training, 24 actors and 24 actions to validation, and 24 each to final test.
- Training sources: 280 two-event pairs. Both arms see the same pairs. Fixed-format arm uses one format; diverse-format arm uses three. These are compared at equal training updates, batch size, optimizer and replay mix.
- Validation: two structurally new forms; final test: two different forms, never used for training or checkpoint selection.
- Each final split contains 24 underlying two-event pairs, both original and reversed orders, two withheld surface formats, and four questions: **384 correlated question instances from 96 rendered sentences** per run.
- Training: 600 AdamW steps per arm, batch 16, learning rate 0.00035, CPU (two threads), 200-step validation interval. **50% new first/last training, 20% old V0.8 *training* grammar, 10% old QA, 10% copying, 10% language rehearsal.** No external teacher LLM.
- Checkpoint selection: improve validation exact-question accuracy while preventing significant regressions on held-out old QA, copying, V0.8 grammar and language loss. **Final test is accessed after both arms' checkpoints are locked.**

### Train/validation/test structure examples

| Training (one for control, all three for diverse) | Validation only | Final test only |
|---|---|---|
| `{a1} did {b1}; {a2} did {b2}.` | `Start {a1} {b1}; end {a2} {b2}.` | `{a1} {b1} before {a2} {b2}.` |
| `{a1}:{b1}. Then {a2}:{b2}.` | `{a1} {b1} -> {a2} {b2}.` | `First {a1}:{b1}. Last {a2}:{b2}.` |
| `One {a1} {b1}, two {a2} {b2}.` | — | — |

The source student had not been trained on these *two-event/four-question* tasks.

## Results — two corrected, independent-seed runs

| Start checkpoint / experiment seed | Untouched starting model | Fixed-format teacher | Diverse-format teacher |
|---|---:|---:|---:|
| V0.8 seed 808 → V0.9 **910** | 10/384 (**2.6%**) | 86/384 (**22.4%**) | **153/384 (39.8%)** |
| V0.8 seed 809 → V0.9 **911** | 12/384 (**3.1%**) | 85/384 (**22.1%**) | **121/384 (31.5%)** |
| Aggregate question predictions | 22/768 (2.9%) | 171/768 (22.3%) | **274/768 (35.7%)** |

**Important:** The aggregate describes 768 correlated predictions, **not** 768 independent examples. It should not be used to claim significance. With two seeds, no confidence interval or statistical superiority claim is justified.

### Which skills actually improved?

| Skill | Diverse seed 910 | Diverse seed 911 | Combined |
|---|---:|---:|---:|
| First actor | 87/96 | 75/96 | **162/192 (84.4%)** |
| Last actor | 14/96 | 14/96 | **28/192 (14.6%)** |
| First action | 10/96 | 8/96 | **18/192 (9.4%)** |
| Last action | 42/96 | 24/96 | **66/192 (34.4%)** |
| **All four correct for one sentence** | **0/96** | **1/96** | **1/192 (0.5%)** |

**Central finding: the full rule was not learned.** Training improved individual answers, especially the first actor, but performance on the first/last question distinctions remained unreliable and fewer than 1% of complete sentences had all four answers right. The model's average score masks pronounced skill imbalance and is not a sufficient mastery criterion.

### Earlier-skill retention for selected diverse-format weights

| Measurement | Seed 910 | Seed 911 |
|---|---:|---:|
| Selected step | 600 | 600 |
| Old QA final, Who? + Action? | **24/24** | **22/24** |
| Previous short-string copy final | **90/90** | **89/90** |
| Earlier language validation loss | 0.23506 | 0.26183 |
| V0.8 grammar validation, sampled 64 examples | 42/64 | 50/64 |
| V0.8 grammar starting level, same sample | 48/64 | 47/64 |

Both diverse checkpoints satisfied the **predefined validation retention gates**, but the second experiment still lost two old QA answers on its final test. This is another reason not to promote either checkpoint.

## Exploratory trial and protocol correction

The **seed 909 exploratory trial** used 70% novel training steps without V0.8 grammar replay. The student began acquiring individual new-answer skills, but its old grammar validation score collapsed; **no checkpoint passed retention gates**, so both arms kept the unchanged starting weights. That exploratory trial was rejected, and its final-test scores were not used to tune the corrected seed-910 and seed-911 final-test sets. The corrected runs added 20% rehearsal of **V0.8 training examples**, not validation/test examples. The discarded pilot JSON and logs remain in the archive for transparency; do not pool it with the final trials.

## Interpretation and next experiment

- **Supported:** More varied short two-event lesson formats improved *individual* exact-answer accuracy relative to a one-format control under an equal update budget in two small trials. Rehearsing previous V0.8 grammar greatly reduced forgetting versus the exploratory trial.
- **Not supported:** Successful acquisition of first-vs-last conditional selection, general reasoning, multi-event understanding, or general linguistic generalization. The weakest role-specific skills and 1/192 all-four-correct expose a major limitation.
- **Next teaching question:** Would a curriculum that deliberately balances and verifies **all four conditional skills**, with contrastive order swaps during training and a balanced checkpoint-selection criterion, improve complete-sentence accuracy on a **newly held-out evaluation**? Future experiments must not reuse the exposed V0.9 final sets for model selection.

**Official stable student remains V0.3.** V0.8 and V0.9 remain research-only specializations.

## Reproduce

Requires the binary V0.8 research weights and generated V0.2 language data from the external archive; these are excluded by `.gitignore`. See `ARTIFACT_HANDOFF.md`.

```bash
python -m pytest -q
python -m mentra.order_curriculum --init-from checkpoints/seed808/mentra-v0.8-compositional.pt --source-dataset-seed 808 --seed 910 --dataset-seed 910 --steps 600 --eval-every 200 --output-dir checkpoints/seed910 --report reports/order_v0.9_seed910.json
python -m mentra.order_curriculum --init-from checkpoints/seed809/mentra-v0.8-compositional.pt --source-dataset-seed 809 --seed 911 --dataset-seed 911 --steps 600 --eval-every 200 --output-dir checkpoints/seed911 --report reports/order_v0.9_seed911.json
```

Local test suite: **64 passed** (57 previously + seven V0.9 tests). Full machine reports and separately preserved `.pt` checkpoint weights are in the V0.9 research archive, along with source, tests and SHA-256 checksums. No paid API calls and no GPU were used.
