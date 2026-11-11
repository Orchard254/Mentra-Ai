# Mentra V30–V31 development adjudication — 2026-11-11

**Verdict: DEVELOPMENTAL_CAUSAL_TRANSFER_SIGNAL; GLOBAL_UNSEEN_TRANSFER_SIGNAL; ORIGINAL_BREAKTHROUGH_NOT_MET.** Research only. Preserve the V28 fresh-seed negative retention verdict and the V46 transfer failure. PR #26 stays draft and unmerged.

## Motivation and pre-existing failure

V29 found no advantage for native-pretrained features over the same-capacity raw-bit-only control when each downstream task had 40 labels; both finished at 225/240. This raised a falsifiable explanation: unrestricted direct raw features and abundant labels let the downstream head learn the source relation independently. V30 therefore tested lower downstream teacher budgets (8, 16, 24 current-task labels) at unchanged architecture, with a trained-source/never-trained-source/raw-only/wrong-source comparison. V31 then reserved one global input test partition shared by all five tasks and excluded from both source and downstream supervised training.

All results below are **development** evidence. V30 primary seeds were used to inspect budgets and weights. V30 extension seeds were selected after seeing earlier outcomes; V31's stricter partitions were designed after seeing V30. These runs are **not** prospectively untouched confirmatory evaluation. V30 reserved seeds 54801–54805 and all V28/V46 reserved fresh seeds were not run. No tuning on reserved fresh evaluation has taken place.

## Architecture, teacher protocol and limitations

- The native MentraLM Transformer is trained on a *provided* six-bit source rule, OR(bit0,bit1), then frozen. The source uses 24 distinct training labels in the main experiments, 80 AdamW optimizer steps and 2,560 label presentations. Three earlier V30 budget scans used 48 source labels, and source counts 8–48 were explored in development.
- Five sequential teacher-defined target skills are XOR(source,bit2), AND(source,bit3), OR(source,bit4), XOR(source,bit5), NAND(source,bit2), with explicit task identifiers. This covers four Boolean operation families but does **not** discover general rule families or new primitives autonomously.
- The smaller routed adapter has a **1,024-parameter shared trainable torso**, five **66-parameter readouts**, and **2,048 persistent consolidation floats**. After each skill, its readout is frozen, while the torso continues to update; current-task examples alone determine future gradients. The 8,232-parameter native source and 64×31 float cached feature bank are additional resources and cannot be omitted from total capacity accounting.
- Every target training stage runs 120 AdamW optimizer steps ×16 sampled current-task labels. Thus each full five-task chain uses **600 downstream optimizer steps / 9,600 downstream label presentations**, plus **80 source steps / 2,560 source presentations** for the pretrained arm. Later skill training is **not** cheaper in steps. The scratch/raw-only control does not pay the source training cost. Validation-label checks (8 per target task) and heldout scoring are distinct from training supervision.
- No earlier task *labels* enter subsequent task gradient updates. The input universe is finite, and the same unlabeled coordinate may be used in different skills; this is not a proof of no reuse of raw observations or general autonomous reasoning. Old task evaluation is read-only and is not used by optimizer.
- Matched controls: native source trained correctly, random untrained native features, raw-only, correctly pretrained hidden features with source-probability suppressed, and same-step native trained on deliberately shuffled incorrect source labels. Additional conceptual/oracle controls are exploratory upper bounds, not deployable methods.

## V30: exploratory source 24 / downstream budget 16 or 24

Five additional developmental seeds 54721–54725; each five-skill arm has **800** final heldout predictions (five seeds × five skills ×32 per skill). Source OR correct-of-64 scores were **64, 56, 56, 64, 64**, so source mastery was not universal.

| Arm | 16 target labels/skill: final /800 | 24 target labels/skill: final /800 |
|---|---:|---:|
| Pretrained correct native features | **656** | **695** |
| Pretrained hidden with concept probability ablated | **662** | **700** |
| Random untrained native features | 573 | 648 |
| Raw bits alone, all native features suppressed | 539 | 621 |
| Identically trained native source with shuffled wrong source labels | 549 | 622 |

At the **same 16 target labels per skill**, correct native pretraining improves final accuracy over raw-only by +117/800, untrained native by +83/800, and mislabelled source by +107/800. This is a **developmental causal-transfer signal**, not definitive independent confirmation.

**Teacher-label trade-off:** a correctly pretrained source using 24 distinct labels plus 16 labels for each of five downstream tasks totals **104 distinct source/target training labels per seed**, compared with **120** for raw-only at 24 per downstream task. Its 656/800 final outcomes exceed the raw-only 24-label arm's 621/800 by +35. However pretrained **680 vs raw-only 600 total optimizer steps**, and **12,160 vs 9,600 total label presentations**; this is a *unique-label-efficiency* improvement, **not** a compute-efficiency or monotonically decreasing marginal-cost result. The 80 source steps are not free. The weaker 3-seed pilot preceding this extension was inspected during development and not pooled as independent evidence.

**Strict retention fails:** V30's source24/target16 extension had net +4 acquired-to-final answer losses; its worst skill-cell loss was three; source24/target24 had net +7 with a worst skill-cell loss of four. Some target tasks are incompletely acquired, particularly XOR. A low forgetting count with low acquisition is not no-forgetting.

**Strength and learning-rate controls:** development sweeps of output-Jacobian consolidation strength (120, 300, 600, 1000, 2000) and shared-torso LR fraction (0, 0.05, 0.1, 0.2, 0.5, 1.0) did not yield a consistently better joint acquisition/retention setting. Lower torso LR sometimes reduced forgetting but weakened acquisition. These post-hoc variations were not used to alter the locked 120-strength / 1.0-factor default above.

## V31: globally unseen input coordinates

Five additional **development** seeds 54901–54905, each with **16 globally reserved input states**. All five target tasks are scored on the same reserved coordinates, excluded from **all** source training, target training and validation. The other 48 state IDs supply each task's 16/24 current training labels and 8 validation labels; cross-task nonprotected input coordinates may overlap. Input exclusion is tested explicitly, including a deliberate contamination mutation that must hard-fail.

| Arm | 16 target labels/skill: final /400 | 24 target labels/skill: final /400 |
|---|---:|---:|
| Correct native pretraining | **327** | **354** |
| Native hidden only | 325 | 354 |
| Random native, no source training | 306 | 330 |
| Raw bits only | 299 | 320 |
| Incorrectly shuffled source labels | 302 | 318 |

With globally unseen coordinates, the pretrained arm gains **+28/400** over raw-only and **+21/400** over random-native at 16 current labels. Its 327/400 is only +7 above raw-only with 24 current labels (320/400), despite 104 vs120 total distinct training labels; this modest advantage is not a robust confirmation. At 24 labels, pretraining gains +34/400 over matched raw-only but causes **15** net acquisition-to-final losses. The correct native source scored **64, 60, 64, 64, 64 /64**; one failed perfect source mastery.

All 5/5 V31 pretrained runs have old routed readout fingerprints preserved and shared-torso movement >0.0001 L2 at every later stage (minimum V31 movement 0.1778 for target16 and 0.4204 for target24). This is real *adapter shared-weight plasticity*, not plasticity of the original pretrained Transformer. Strict no-forgetting, full new-skill mastery and progressive decline in later skill computation remain unachieved.

## Additional V31 post-hoc mechanism debugging

The measured EWC/retention comparison is now stronger than a presumed benefit of the consolidation mechanism. On exactly the same five V31 development seeds, model capacity, target split, and 120 optimizer steps per task:

| Target labels per skill | No EWC: final/400, net lost | EWC=120: final/400, net lost | EWC=300: final/400, net lost |
|---|---:|---:|---:|
| 16 | 275, **62** | **327, 2** | 323, 3 |
| 24 | 286, **81** | **354, 15** | 353, 12 |

Thus EWC causally improves old-task retention and final accuracy relative to no EWC, but does not solve strict no-forgetting. Increased importance strength did not consistently beat the original 120 coefficient.

A separate output-Jacobian estimation ablation tested 8,16,24 *current-task training states* when each task had 24 labels (old tasks' examples were never replayed). With 8 states: final **354/400** and 15 net forgotten; with 16 or24 states: **350/400** and 11 net forgotten. At the 16-label target budget, increasing Jacobian states 8→16 changed final **327→324** and net forgetting **2→3**. More Fisher-like observations add gradient work and slightly improve one retention aggregate while hurting accuracy, not a joint breakthrough. These experiments followed inspection of original V31 results and are strictly **post-hoc development diagnostics**.

Local raw ablation SHA-256:
- V31 EWC-strength controls: `bc7de9b1a2bda79fd7636cc46c7de1e5baf25b45fc5e4fb55b1fca316d6c9f64`.
- V31 current-task Fisher sample-size controls: `9d871b60898d0d6e698fe2f0a33d9e1b329766f5c61dfd590ae3077d306c3292`.

## Reproducibility, tests and evidence

Local Python 3.13.5 / PyTorch 2.10.0+cpu; Torch threads=2, current session's CPU runtime. Executed the exact V30/V31 source files and **22/22 focused local tests PASS** with:

`PYTHONPATH=. OMP_NUM_THREADS=2 python -m unittest discover -s tests -v`

The tests include source/target split barriers, no prior target labels in gradient-enabled contexts, old readout fingerprint protection, current target teacher accounting, globally withheld input exclusion, and deliberate injection of forgetting and withheld-state contamination. Tests fail when these gates are intentionally violated. No full original repository integrated suite or GitHub Actions training was performed. The underlying native model/bridge and V28 routed classes were locally reconstructed from the live GitHub implementation with matching functional paths, **not byte-for-byte exact upstream dependency copies**; therefore the numerical reproduction against a full native repository checkout remains necessary. Do not confuse locally run tests with remote CI.

Raw local result SHA-256 values:
- V30 original source48 exploratory: `937e6c0721eb1364e688a3fc969016713bf9c630e018c3c023a942b4226495dc`.
- V30 source24 pilot, 3 seeds: `b62766006a567a3b1b51ee72a554e497d5b4bdc566b8a65dcca1ca94f7281852`.
- V30 source24 extension, 5 seeds: `f8ead6a21151b1a23923599ceb285eefe275be456cf26ce5b0319398793f2d04`.
- V31 global-heldout, 5 seeds: `f742a7ad59de46c8ac31fa02204d4c3ee516f48fbd279689f2cbc157892e8dc9`.

Complete raw JSON and the exact local test environment are preserved in the conversation evidence archive, not claimed as committed GitHub artifacts. This report and the source/test files are committed on the existing PR branch without merging or modifying historical verdicts.

## Scientific next step

**Do not prematurely run V30 sealed seeds.** Before prospectively confirming the positive transfer signal, replicate these experiments on exact repository dependencies; lock a globally held-out split and native source-training budget; predeclare an appropriately optimized scratch control and aggregate per-seed transfer/retention gates; then test sealed seeds once without tuning. Separate cumulative teaching cost from marginal new-skill cost. A successor experiment should replace the supplied fixed OR operator and explicit task bit identities with adaptive inference of useful reusable relations. Until then: **partial native-to-head transfer signal only; original Mentra breakthrough NOT MET**.
