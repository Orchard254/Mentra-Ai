# Mentra V0.10 — Balanced contrastive first/last questions

**Research-only milestone. Do not promote V0.10; the official stable model remains V0.3.**

## Hypothesis

V0.9 showed some improvement at individual questions but only **1/192 fully correct two-event sentences** across its two final evaluations. V0.10 tests a narrower training-method change: present all four questions for both the original event order and reversed event order in the *same minibatch*. This grouped, contrastive lesson may encourage consistent role selection. Both arms use the same examples and the same total gradient updates; the control samples a single question skill per new-lesson batch.

The experiment is performed with **254,592-parameter, 64-byte-context, CPU-trained byte-level Transformer** weights, continuing from the V0.9 research checkpoints, not from official V0.3. No external teacher API or GPU used.

## Data isolation and controlled design

- Training sentences use three **existing V0.9 training formats**. V0.10 validation uses two additional formats; a separate two-format final test is not inspected until both training arms have selected their checkpoints.
- Synthetic 3–4-character words come from the same nine-character alphabet used in previous experiments, but exact words from V0.5 through V0.9 (including pilot 909 and corrected 910/911) are excluded.
- V0.10 experiment seeds 1010–1013 use **mutually disjoint lexical pools**, including across training/validation/test. The first two seeds were exploratory, and their now-exposed final tests were not reused for selecting the corrected protocol.
- Each final evaluation uses 24 distinct underlying two-event pairs, both forward and reverse orders, two sentence formats, and four questions: **384 correlated predictions from 96 rendered sentences per seed**. These are not independent samples.
- A correctly answered sentence requires **four exact matches**: first actor, last actor, first action and last action. Distinct actors/actions make guessing one repeated word insufficient.
- The control and treatment draw from exactly the same eight-example grouped training corpus. The contrastive arm trains using minibatches of complete question-and-order groups, while the ordinary arm draws single-skill batches.
- Checkpoints are selected on validation, lexicographically prioritizing (1) fully correct sentences, (2) worst-role accuracy, and (3) overall question accuracy, subject to separate retention gates for V0.9 questions, V0.8 grammar, original QA, copying and language validation loss. The exposed final-test scores were **never selection criteria**.
- Matched **600 gradient updates per arm, batch 16**, same optimizer and starting weights within each seed. *Examples sampled, sequence lengths and per-example token counts need not be identical.*

### Curriculum budget (corrected protocol)

55% new V0.10 first/last questions; 15% earlier V0.9 training-only examples; 10% V0.8 training-only grammar; 10% original QA; 5% V0.5 copying; 5% V0.2 language replay.

The corrected experiments use learning rate **0.00015** and gradually introduce contrastive groups after **100 warm-up updates**. Validation after steps 200, 400 and 600. Training seed equals dataset seed. Both arms share the warm-up protocol and learning rate; only the contrastive arm changes minibatch grouping after warm-up.

## Exploratory, unsuccessful trial (do not pool)

The initial seeds 1010/1011 used a higher learning rate (**0.00035**), 400 steps and **no warm-up**. Both contrastive runs regressed on retained capabilities; **neither earned a new selected checkpoint** (step 0 kept the source weights). The ordinary arm selected step 200 in each run, but neither mastered all four answers. We inspected these trial results, classified the protocol as exploratory and moved to *fresh* lexically disjoint final evaluations for seeds 1012/1013.

The original machine reports and logs remain in the artifact archive. These exposed pilot final sets are no longer eligible for unbiased subsequent model selection.

## Corrected final results (two independent seed/starting-checkpoint runs)

| Run | V0.9 unchanged starting weights | Ordinary training | Gradual contrastive training |
|---|---:|---:|---:|
| V0.9 seed 910 → V0.10 **1012** | 14/96 (**14.6%**) | 22/96 (**22.9%**) | **26/96 (27.1%)** |
| V0.9 seed 911 → V0.10 **1013** | 4/96 (**4.2%**) | 8/96 (**8.3%**) | **11/96 (11.5%)** |
| **Combined, complete sentences** | **18/192 (9.4%)** | **30/192 (15.6%)** | **37/192 (19.3%)** |

**Difference of seven complete sentences between arms across 192 correlated cases.** Both corrected seeds point in the same direction, but two seeds and correlated samples are inadequate to establish general statistical superiority or a reusable skill.

### Individual question accuracy

| Experiment | Ordinary correct / 384 | Contrastive correct / 384 | Ordinary checkpoint | Contrastive checkpoint |
|---|---:|---:|---:|---:|
| Seed 1012 | 251/384 (65.4%) | **256/384 (66.7%)** | step 400 | step 600 |
| Seed 1013 | 214/384 (55.7%) | **236/384 (61.5%)** | step 600 | step 200 |

### Earlier-skill retention

| Test (selected models) | Ordinary 1012 | Contrastive 1012 | Ordinary 1013 | Contrastive 1013 |
|---|---:|---:|---:|---:|
| Original Who? + Action? exact | 24/24 | 23/24 | 24/24 | 24/24 |
| V0.5 copy exact | 90/90 | 90/90 | 89/90 | 90/90 |

All selected checkpoints passed **validation-based** QA, copying, V0.8 grammar, earlier V0.9 order-question and language-loss gates. Some small regressions remain in final tests, so none is promoted.

## Crucial unresolved issue

**Three of the four selected corrected checkpoints achieved 0/96 fully correct sentences on the separate validation structures.** The exception was **ordinary training at seed 1012, selected step 400, with 1/96**. Contrastive models in *both* seeds achieved 0/96 validation all-four, so their selection relied on the **secondary worst-role accuracy**, not the intended primary metric. The final-test formats appear easier than the withheld validation formats. This serious validation-distribution weakness limits the strength of the V0.10 finding: we cannot claim a reliable all-four checkpoint-selection mechanism.

V0.10 demonstrates a modest, non-conclusive increase on two specific held-out format sets. The best corrected candidate still failed **70 of 96** complete sentences in seed 1012 and **85 of 96** in seed 1013. This does not establish full-rule mastery or broad natural-language comprehension.

## Engineering and preservation

- **71 local automated tests passed** (`python -m pytest -q`), including seven new tests covering lexical isolation across four seeds, paired-order swaps, exact eight-example group formation, retention gates, validation ranking and a tiny complete training run.
- Starting checkpoint SHA256 hashes, matching the preserved V0.9 research archive:
  - `checkpoints/seed910/mentra-v0.9-diverse.pt`: `1fe387fa8f197c9c14be2930f7b534c33fa9a2d7ea030b346355e7fee3e33df2`
  - `checkpoints/seed911/mentra-v0.9-diverse.pt`: `abcf4f287a1d73877d8a3d251b4a55335503624fc99c49090ecbee0d18267858`
- New model weights and machine JSON reports are excluded from ordinary Git history. The downloadable V0.10 archive contains all lineage checkpoints, report JSON, training logs and checksums.

## Reproduce

```bash
python -m pytest -q
python -m mentra.contrastive_curriculum \
  --init-from checkpoints/seed910/mentra-v0.9-diverse.pt \
  --previous-order-seed 910 --source-dataset-seed 808 \
  --seed 1012 --dataset-seed 1012 --steps 600 --eval-every 200 \
  --warmup-steps 100 --lr 0.00015 --batch-size 16 \
  --output-dir checkpoints/seed1012 \
  --report reports/contrastive_v0.10_seed1012.json
python -m mentra.contrastive_curriculum \
  --init-from checkpoints/seed911/mentra-v0.9-diverse.pt \
  --previous-order-seed 911 --source-dataset-seed 809 \
  --seed 1013 --dataset-seed 1013 --steps 600 --eval-every 200 \
  --warmup-steps 100 --lr 0.00015 --batch-size 16 \
  --output-dir checkpoints/seed1013 \
  --report reports/contrastive_v0.10_seed1013.json
```

## Next research decision

Do **not** simply add more question types or increase model size. Investigate the gap between *validation and final-format difficulty*, calibrate whole-sentence success rates across multiple unseen structural families, and test more carefully designed role-comparison/copying objectives. Define a new untouched final test with multiple source and structure splits; make checkpoint selection robust to difficult validation families. These results do not yet justify an API teacher or GPU expenditure.
