# Mentra V17 — Neural capacity saturation and reusable operator templates

**2026-11-09. Scientific outcome: FULL SEVEN-SKILL MASTERY FAILED; PARTITIONED-HEAD COMPARISON FAILED; IMPROVEMENT OVER NAIVE SHARING PASSED.** This is a finite 64-state Boolean study using a genuine PyTorch-trained-and-frozen native MentraLM source; it is not autonomous operator discovery or shared-weight lifelong-learning certification.

## Integrity and publication status

The [V17 remote preregistration](NATIVE_CAPACITY_REUSE_V17_REMOTE_PREREG_LOCK_2026-11-09.md) was committed and fetched back at commit **837038acd82939810e313f41541d2957da00ad2c**, **before** fresh seeds 35201–35205 were evaluated. That precommit contains exact SHA-256 locks for the tested code and details of the five arms, training budget, heldout partition and failure gates. Development seeds 35101–35103 were excluded from fresh adjudication. All 5/5 fresh runs were retained and no post-fresh tuning occurred. Local Python 3.13 / PyTorch 2.10.0+cpu regression suite: **238/238 tests passed before and after**. No full original-repository CI, GitHub Actions or Foundation gate modifications.

**Publication boundary:** The GitHub research branch currently stores the preregistration and this adjudication. Its **executable V17 source, test files and full raw results are supplied in the conversation evidence archive**, but they are **not ordinary source files committed to the branch** in this checkpoint. Do not describe this as a verified source-code merge or a full repository test. Previous native-model and V14–V16 files were not edited. PR #26 remains draft and unmerged.

## Five reserved seeds × seven skills (16 heldout answers each)

| Arm | Correct / answered | Coverage / 560 | Target optimizer steps |
|---|---:|---:|---:|
| **Frozen neural family pool (max 3 ×42-param experts)** | **461/464** | 464/560 | **1,210** |
| 7-way partitioned neural head (626 params) | 450/560 | 560/560 | 3,570 |
| Naive shared neural head (626 params) | 280/560 | 560/560 | 3,560 |
| 5-way partitioned head, two tasks refused | 324/400 | 400/560 | 2,530 |
| Family pool on untrained source | 15/16 | 16/560 | 4,100 |

Every trained native source scored 16/16 on heldout = **80/80**, and its frozen fingerprint was unchanged. The family pool was **fully mastered on only 1/5 fresh seeds**; its other successes were conditional on abstaining from unmastered skills. Conditional accuracy among answered predictions, **461/464**, is not 461/560 coverage-adjusted accuracy. The untrained-source control answered only 16 questions and cannot be reported as 15/560 conditional accuracy.

| Seed | Family pool correct/covered | Partition7 correct/112 | Naive correct/112 | Eighth NAND |
|---|---:|---:|---:|---|
| 35201 | 77/80 (3 errors) | 94 | 63 | **Unexpectedly reused expert** |
| 35202 | 96/96 | 96 | 44 | Refused |
| 35203 | **112/112** | 84 | 47 | Refused |
| 35204 | 80/80 | 88 | 69 | Refused |
| 35205 | 96/96 | 88 | 57 | Refused |

**Prespecified gates:**
- **PASSED:** source integrity, no old task-label replay, immutable published experts.
- **FAILED:** full 7-skill mastery **1/5 vs required ≥4/5**; stages4–7 all reused in only **1/5 vs required ≥4/5**.
- **PASSED vs naive:** family pool beat naive on **5/5 paired seeds**.
- **FAILED vs partition7:** family pool won **2**, lost **2**, tied **1**; required ≥4 wins.
- **FAILED eighth-family refusal:** NAND refused in **4/5**, versus 5/5 target.
- **PARTIAL:** zero optimizer updates on individual reuse stages, but not all stages reused successfully. No general decreasing marginal cost.

## Mechanism of false certification (posthoc same-seed analysis, not new confirmation)

On seed **35201**, a neural expert accepted as **XOR(source,bit2)** passed **24/24 train+validation checks** but scored **13/16 on heldout XOR**, and **56/64 on the entire finite XOR domain**. The identical frozen expert in fact scored **64/64 on NAND(source,bit2)**. The eighth NAND challenge consequently matched its observed training/validation labels and was reused. **NAND predictions were not themselves false**; the failure is that the learner had frozen an unintended **NAND-like operation under an XOR skill identity**. It did not have enough discriminating evidence before certification. The 64-state diagnostic is a declared **posthoc replay** and was never used for fresh checkpoint selection or post-hoc tuning.

## Complete cost ledger and limitations

Across five seeds, source training cost **400 optimizer steps and 12,800 source-label presentations** (5×80×32), using the real **8,232-parameter MentraLM**. Family pool spent **1,210 target optimizer steps =19,360 repeated minibatch presentations**, versus partition7 **57,120** and naive **56,960** target presentations. The family pool also inspected **7 skills ×24 current-task labeled checks ×5 seeds =840** train+validation checks plus **120** eighth-task checks; those checks overlap training states, so do not add them as disjoint new observations to presentation counts. Source+target repeated presentations: pool **32,160**, partition7 **69,920**, naive **69,760**.

These are **not comparable systems at equal task-information cost**: the small pool receives an explicitly provided correct operand bit, while shared heads receive a task identity code. Source pretraining and operator/feature induction are engineered for a known six-bit world. Model correctness can fail even with training/validation perfection. Finite capacity preserves frozen experts but blocks genuinely new operations. No language tasks, raw modality grounding, updated shared Transformer weights, real CPU/latency benchmark or independently sealed external dataset are established.

## Audit artifacts and next decision

The original per-seed fresh JSON is **175,536 UTF-8 bytes**, SHA-256 **b37cfed0608d3636b7fe49721d723d05e5ac4f2165880d33e75f5480840fe853**. The full original code/tests, frozen local protocol, logs and posthoc replay are in the separate conversation ZIP. The SHA-256/source locks in the GitHub prereg remain unchanged; a regenerated same-seed record is a replay, not an independent replication.

**Next experiment:** V18 should require discriminating coverage of all relevant source/operand combinations and independent held-aside audits **before** freezing/reusing a neural operator; test adversarial nonrepresentative train/validation partitions and a new fourth family. Compare against source-aware, equal-schema baselines rather than naive heads with weaker task information. V17 remains a failed full-mastery gate, not a lifelong-learning breakthrough.
