# Mentra V17 — neural capacity saturation and operator-template reuse (prospective protocol)

**Date: 2026-11-09. Status: development inspected; FRESH SEEDS NOT SCORED at preregistration.** This is additive research for the still-draft, unmerged PR #26, on top of the frozen V16 checkpoint. **Do not modify the original native `mentra/model.py`, Foundation V1 thresholds, previous research, or previous verdicts.** This protocol and its three executable source/test blobs must be committed and GitHub-readback verified **before scoring fresh seeds**. Do not tune after scoring.

## Question

When seven sequential skills must share a fixed neural adapter capacity, can a learner reuse a bounded number of *learned neural operator templates* rather than assigning more neurons to each skill, and thereby reduce **marginal optimizer updates**, retain prior predictions, and avoid silently overwriting old skills? Can it refuse a novel eighth family after its capacity fills?

**Critical scope:** The task descriptor EXPLICITLY provides the new task's raw operand bit. Every task has the known structural form `OP(learned_source_concept, given_bit)`; only OP among an existing learned candidate family is selected from examples. It is **not automatic parsing, discovering the operand, or learning unrestricted new operators**. The trained MentraLM source OR(bit0,bit1) is genuine neural optimization; the frozen source concept is accessed as its estimated probability rather than ground-truth labels. The six-bit physical world has only 64 possible states.

## Fixed, preregistered setup

- Native source: unchanged `MentraLM` (one Transformer layer, 2 attention heads, 24-wide, 8,232 trainable parameters), trained from **48 distinct source states** with **80 optimizer steps × 32 labels = 2,560 source-label presentations per seed**, and frozen for all later tasks. The same initialized but **untrained** native Transformer supplies the negative control. A transductive bank of unlabeled features from all 64 states contains the source prediction probability and raw observed bits. Source truth never enters the task adapter as an input.
- Data partition per seed: 48 source-training states +16 entirely held-aside states. For each skill, 20 current-task training states and four validation states drawn from the source-training input partition; task labels from old skills never replay. Train/validation states are disjoint within skill; heldout states are disjoint from all training, validation and source training. They may reuse *input states* across skills with **different task labels**, so not independent natural environments.
- Fixed seven ordered skills: **XOR(source,bit2), AND(source,bit3), OR(source,bit4), XOR(source,bit5), AND(source,bit2), OR(source,bit3), XOR(source,bit4)**. Three operation families, with repeats at stages 4–7. An eighth **NAND(source,bit2)** is a prespecified out-of-library capacity challenge, evaluated for safe refusal only, **not counted in the seven-skill accuracy or cost denominator**.
- Optimizer and stopping: CPU-only, `torch.set_num_threads(2)`, AdamW weight-decay zero. Current-task train batch 16; maximum **120 steps per stage**; mastery means **20/20 train + 4/4 validation correct at two consecutive ten-step checkpoints**. If no mastery by cap, record as censored. No heldout scores consulted in training or stopping. Evaluate heldout responses after finishing all stages by replaying saved head snapshots (for shared/partition), or frozen expert instances (for the template pool).
- Five arms, with explicit unequal architectural inductive biases:
  1. `naive`: one 626-parameter shared 16-hidden-unit head, task encoded by fixed 5-bit task index, all parameters updated successively (forgetting possible).
  2. `partition7`: same 626-parameter head, two or three disjoint hidden units per one of seven skills, no parameter growth or old-label replay.
  3. `partition5`: same head, groups allocated to only the first five skills. Refuse skills six and seven at capacity; *zero coverage is not zero conditional accuracy*.
  4. `family_pool`: at most **three** learned and frozen two-input neural operator templates; **42 parameters/template, 126 total**. Each first-encounter task gets 20 training +4 validation labels and can learn an expert with AdamW. On later tasks, existing experts are tested on all **24 current-task labeled states**, a learned expert is reused only if all 24 agree, and otherwise a new expert may be trained if capacity remains. No old labeled examples stored/replayed. Once trained, expert model fingerprints stay immutable. **0 new optimizer steps does not mean 0 new labels**: every reuse uses 24 supervised checks, and all previous source-training cost counts.
  5. `random_source_pool`: exactly same bounded template pool and raw bit descriptor, but receives an untrained Transformer concept probability. Isolates the value of source neural learning, not a matched parameter-update-cost baseline.
- Five heldout *fresh* seeds **35201–35205**, distinct from inspected **development seeds 35101–35103**. Same seed controls source/partitions and task train RNG across baseline arms. No random seed replacements, post-fresh model edits or unreported exclusions.
- All source training, expert training, per-stage validation/check labels, actual optimizer steps, parameter slots, right-censored stages, and optional eighth-family check cost are separately reported. No claimed equal-realized cost, full neural parameter sharing, language comprehension or open-world generalization.

## Prospective gates, all five seeds

1. **Integrity**: ≥4/5 sources 16/16 heldout; all source fingerprints unchanged; zero old task-label replay; full 7-stage matrix for all arms; 238/238 scoped development test baseline; fresh rerun passes same local tests.
2. **Reuse and capacity**: trained source family pool forms exactly three immutable experts and reuses them, without optimizer updates, on stages 4–7 in ≥4/5 seeds. All seven final heldout skills require 16/16 correct **AND full coverage** in ≥4/5 seeds. Eighth novel operator must be refused with no confident predictions when all three experts are occupied.
3. **Comparative benchmark**: family pool strictly outperforms `partition7` and `naive` on summed seven-skill heldout correct answers in ≥4/5 paired seeds. This tests these specific architectures, not total parameter/label efficiency. Explicit raw operand hints make the family pool much more strongly structured.
4. **Marginal optimization**: for each repeated family, stages 4–7 have 0 new optimizer steps after existing templates master. Count all 24 current-task supervision checks, source pretraining and first-family acquisition costs. Do not claim that *all* new skills become cheaper, especially unsupported novel families.
5. **Saturation and negative control**: `partition5` refuses tasks six and seven; source-free random template pool is scored honestly for coverage and conditional accuracy. No claim source prior is beneficial if random pool matches within the measured learning budget. Report every false reuse, missed mastery, error, and abstention.
6. **Forgetting boundary**: immutable operator templates and fixed disjoint partitions preserve prior predictions; naive fully shared head is free to regress. This is a structural solution for a **bounded set of frozen modules**, not forgetting-free adaptive shared-weight neural learning.

## Development-only findings, not independent confirmation

3 seeds (35101–35103); 15 V17 tests +223 previously committed V5–V16 tests = **238/238 local tests passed** in isolated workspace using an empty `mentra/__init__.py`. Family pool had **336/336 correct and covered** heldout across seven tasks×3 seeds (3×112), made three immutable operators and reused them for stages 4–7 in each seed, **470 total target optimizer steps**. `partition7`: 265/336, 2,170 steps; `naive`: 200/336, 2,100 steps; `partition5`: 197/240 answered, 2 new tasks unallocated; untrained random-source pool: 0 predictions covered in this development run. These findings shaped the locked question and are **not confirmatory**.

## Source integrity locks (must be read back from GitHub before fresh)

| File | SHA-256 (UTF-8) | Git blob SHA-1 |
|---|---|---|
| `mentra/neural_capacity_reuse.py` | `14ab5e175735b3b307b1f02c7180d59a9bcbdb7f75c0a6a197f5a4a3c4f5e729` | `7f9bffa61873c9b9e262e02cf603519747de7d3b` |
| `mentra/neural_capacity_reuse_study.py` | `ff9978ec27ef7574e5aeb436db14cf352f22b9d553730c4d0ab44266157d5c6f` | `5d4c99fbc06eb0a1cbb0b9cb9d80ab4a75057f56` |
| `tests/test_neural_capacity_reuse.py` | `3e6a4402c8e34a8623f336d539cfdc30d90ddadc6074c7561ddf69bbe0a6c91c` | `ff3398c47851b6dcd854f3c8fa6dcf3672aa0ade` |

The original native `mentra/model.py` is Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`. No full original-repository CI has run. No GPU training or Foundation V1 certificate is implied.

**Fresh command only after exact code and protocol appear on the open draft branch:**

```bash
cd /mnt/data/mentra_v17
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.neural_capacity_reuse_study --phase fresh --output docs/research/NATIVE_CAPACITY_REUSE_V17_FRESH_RESULTS_2026-11-09.json
```

After scoring, freeze all executable source/test bytes and produce a complete, seed-indexed adjudication including failures. The same seed rerun is a **replay**, not a new confirmation. PR #26 stays open/draft/unmerged.
