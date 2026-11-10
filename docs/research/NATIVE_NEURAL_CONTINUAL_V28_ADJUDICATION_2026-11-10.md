# Mentra V28 — five sequential neural skills, prospective fresh-seed adjudication

**2026-11-10. Verdict: NEURAL_SHARED_RETENTION_UTILITY_PASS; ACQUISITION_PASS; SHARED_WEIGHT_PLASTICITY_PASS; CAPACITY_AND_CPU_GATES_PASS; STRICT_RETENTION_GATE_FAIL; DECLINING_MARGINAL_COST_NOT_ESTABLISHED.** Research only, draft PR #26, no merge and no change to frozen Foundation thresholds or earlier negative V17–V27 outcomes.

## Integrity and independence

- Prospectively committed V28 protocol **`406f010376ac298d4568fbc5748b3678612ca266`**, before using the five reserved seeds. Original implementation, tests, frozen native model and bridge, and protocol Git blob SHA-1 values were verified on GitHub and also computed from the exact local files before scoring. The PR was draft/unmerged at pre-run readback.
- Ran locked **20/20 local V28 tests** successfully before training, with `OMP_NUM_THREADS=2` and PyTorch `2.10.0+cpu`; **full original repository CI was not run**. No post-run change to the evaluated V28 method, 120 importance strength, five task definitions, train/test partitions or decision thresholds.
- Five untouched independent native source seeds **54401–54405**; all **5/5 pretrained native MentraLM OR models achieved 64/64** on the finite six-bit source truth and their fingerprints remained frozen. Each source was reused by seven head-learning arms on identical task/split conditions. The 400 heldout target answers per arm are correlated across the same **five neural source training seeds**; these are not 400 independent neural trials.
- Tasks: explicit identifier, in order `xor_2, and_3, or_4, xor_5, nand_2`. Per seed/task, **40 training / 8 validation /16 heldout** input states. Later optimizer stages saw no earlier skill labels, though the 64 frozen-source unlabeled feature coordinates are accessible. Only a task-conditioned small neural head or a 1,024-parameter shared torso plus routed small readouts learns the five target tasks; the pretrained MentraLM Transformer itself does not update after the source stage. No natural language, new primitive operators or unrestricted relationship invention is tested.

## Actual fresh results: all seven arms

Five seeds ×five sequential tasks ×16 final unseen states = **400 possible** final target answers per arm. Acquisition correct means the sum of just-learned skill heldout predictions immediately after its own stage; final correct means all five retested after stage five.

| Arm | Immediately acquired /400 | Final /400 | Net lost | Trained head parameters | Extra protection floats |
|---|---:|---:|---:|---:|---:|
| Naive shared head | 392 | 273 | **119** | 1,250 | 0 |
| Online single-head consolidation | 345 | 336 | 9 | 1,250 | 2,500 |
| Protected projected updates | 391 | 275 | **116** | 1,250 | 75,000 |
| Independent heads (isolation reference) | 397 | **397** | **0** | 6,250 | 0 |
| Routed shared torso, unprotected | 393 | 293 | **100** | 1,354 | 0 |
| **Routed torso + online consolidation** | **387** | **376** | **11** | **1,354** | **2,048** |
| Routed torso frozen after skill one | 353 | 353 | **0** | 1,354 | 0 |

The routed-consolidated method produced **376/400=94%** final correct, versus **293/400=73.25%** for the **same architecture** without consolidation and **353/400=88.25%** when the torso is frozen. Thus it improves by **+83** and **+23** correct answers respectively, satisfying both preregistered primary contrasts. Its **387/400 immediate acquisition** also satisfies the plasticity score, with every seed acquiring at least 70 of 80 targets immediately. The independent reference still exceeds it at **397/400**, with almost twice the persistent float values and no need to protect shared updates. The single-head consolidation alternative retains more than naive but begins with substantially weaker skill acquisition (345 vs 392), illustrating the stability–plasticity tradeoff. The protected-projection approach failed to protect retention.

## Prespecified strict retention failure

The routed-consolidated method's per-seed immediate acquisition → final scores were **54401 80→72**, **54402 78→77**, **54403 72→72**, **54404 80→80**, **54405 77→75**. It met one preregistered retention conjunct: **23/25** seed-by-skill cells lost at most one of sixteen. But two cells on seed **54401** lost **four** answers each: skill 1 `xor_2` **16→12** and skill 4 `xor_5` **16→12**. Overall **11/400** acquisition-to-final net answers were lost, exceeding the preregistered maximum **8**. Therefore the **strict retention gate FAILS**, even though final accuracy and primary usefulness passed. The mixed result must not be redefined as complete no-forgetting.

Per-seed routed consolidated heldout scores immediately after each skill, then after all five:

| Source seed | Acquisition by skill | Final by skill | Total acquired → final |
|---|---|---|---|
| 54401 | 16,16,16,16,16 | **12,16,16,12,16** | 80→72 |
| 54402 | 15,16,16,15,16 | 14,16,16,15,16 | 78→77 |
| 54403 | 16,15,16,9,16 | 16,14,16,10,16 | 72→72 |
| 54404 | 16,16,16,16,16 | **16,16,16,16,16** | 80→80 |
| 54405 | 14,16,16,15,16 | 13,16,15,15,16 | 77→75 |

One source seed (54403) struggled to acquire `xor_5` (9/16 at its own stage, final 10/16). This is a genuine acquisition weakness, even though its later performance improved slightly. Other apparent no-loss cases can occur at incomplete mastery. Freezing old readouts alone does not guarantee old correctness when the shared torso changes.

## Shared representation and capacity gates

- The routed consolidated **1,024-parameter shared neural torso moved by >1e-4 L2 at all later stages on all five seeds**. Prior skill readout weights had identical fingerprints at every stage. The frozen torso control moved by **exactly zero** on stages 2–5 for every seed. Therefore later skills genuinely changed shared trainable neural parameters, even though the old Transformer backbone remained frozen.
- All five 66-parameter readouts were allocated at initialization (the 1,354-parameter total is not artificially reduced by ignoring unused heads). Consolidation adds **1,024 importance +1,024 anchor float32 values**, persistent total **3,402 floats** versus **6,250** neural floats for independent heads (both exclude the same pretrained frozen native source and transient optimizer buffers). Head capacity **grows with task count** and explicit routing is used; this is not fixed-parameter infinite lifelong learning.
- Every neural training arm had exactly **220 optimizer steps ×16 current-task label presentations per skill =1,100 steps/17,600 presentations per seed**. The source had 80 steps ×32 presentations per seed. With five sources reused across seven head-training arms: **400 shared source steps /12,800 source presentations**, plus **38,500 head optimizer steps /616,000 current-target training presentations across seven arms**. Total known **38,900 optimizer steps /628,800 supervised label presentations**. Validation and test labels were read only for scoring, not for old-task replay or stopping/tuning fresh training.
- Actual summed routed training CPU process times across five fresh seeds: unprotected **4.647 seconds**, consolidation **5.906 seconds**, frozen torso **4.176 seconds**. Consolidated/unprotected ratio **1.2709×**, less than preregistered 2.0× upper bound. This is local-process CPU, not hardware-normalized compute; it excludes native-source cost, which is common to all arms, and some other training overhead outside timed loops.
- First validation mastery steps are recorded as **diagnostics** in the raw per-stage results; all task stages nevertheless trained for 220 steps. **No decline in examples or steps per later skill is established.** Exact output-Jacobian consolidation requires additional per-skill gradient computations and stores weight importance, unlike naive fine-tuning.

## Gate-by-gate verdict

1. Native source: **PASS** — 5/5 64/64, frozen.
2. Primary consolidated final accuracy and matched baselines: **PASS** — 376≥360, +83≥60 naive, +23≥20 frozen.
3. New-skill acquisition: **PASS** — 387≥360 immediate and 5/5 seeds ≥70/80.
4. Strict retention/no-forgetting: **FAIL** — 23/25 protected cells passes, but 11 net forgotten exceeds ≤8 threshold.
5. Shared weight plasticity and readout integrity: **PASS** — real torso updates all subsequent skills; prior readout weights unchanged, frozen-torso control exact zero.
6. Persistent capacity: **PASS** — 3,402 floats vs 6,250 independent head weights, common native source excluded.
7. Local CPU efficiency: **PASS** — 1.2709× ≤2.0×.
8. All arms and evidence completeness: **REPORTED**, including negative gradient-projection and single-head results.
9. Lower marginal cost: **NOT ESTABLISHED**, fixed 220 steps/task.
10. Complete original repo CI: **NOT RUN**; only the 20 scoped V28 tests were verified.

## Evidence and next hypothesis

The complete untouched fresh raw JSON is **245,810 UTF-8 bytes**, SHA256 **`32f9abf8370f946b9e8c5f57f800a8f3029be01aea8a721f52e8f54cef965370`**. It contains seven arm traces for all five seeds, all per-stage scores, native source checksums, explicit training/validation/test details, parameter/update movement, label counts and timings. The repository carries a compact machine-readable summary and this adjudication; full raw data are provided separately as a conversation evidence archive, **not claimed committed to GitHub**. A replay of these five seeds is not an additional independent replication.

**Next scientific bottleneck:** preserve the shared-torso benefits while eliminating the two severe old-skill drops on an independent development population, without exceeding the same 1,354-parameter model/2,048-float consolidation memory and 220-step training/label budgets. Candidate mechanisms include adaptive protection strength based on current-task gradient conflict, online bounded trust regions or better importance estimation; each requires independent *new* development seeds, an equal-capacity consolidated control, a preregistered untouched test, and explicit reporting of retained accuracy **and** new-skill acquisition. Do not use the now-inspected V28 fresh seeds for tuning or claim that online consolidation solved indefinite learning.

PR #26 remains **draft/unmerged**. Earlier Foundation V1 threshold file and prior negative V0.45/V17–V27 findings are unchanged.
