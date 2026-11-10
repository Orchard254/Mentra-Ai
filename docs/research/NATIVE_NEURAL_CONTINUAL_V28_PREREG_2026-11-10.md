# Mentra V28 — five sequential neural skills: prospective protocol

**Locked 2026-11-10 BEFORE fresh seeds 54401–54405.** Commit and fetch this protocol plus all source Git hashes before reserved seed scoring. Keep PR #26 draft/unmerged. Preserve all frozen Foundation V1 thresholds and earlier negative results.

## Research question and hard limitations

Does a shared trainable neural extractor with online output-Jacobian consolidation retain five sequential skills (without replaying previous task labels) better than the same neural architecture without consolidation or frozen after the first task, at lower persistent capacity than five independent heads? The native MentraLM source is pretrained FIRST and then frozen: the new skill learning modifies a smaller neural head/torso, NOT native transformer weights. Tasks are explicitly routed, hand-authored six-bit Boolean classification (XOR, AND, OR, XOR, NAND); this is not language understanding or invention of new operations.

## Prespecified execution

- Native MentraLM trains OR(bit0,bit1) with 48 source states, 80 AdamW steps times 32 examples; then freezes. Feature bank: native 24-dimensional hidden states, source probability and six raw binary bits =31 dimensions, computed for all 64 states without new-task labels.
- Five tasks in order xor_2, and_3, or_4, xor_5, nand_2. Per seed/skill, partition **only by seed and skill index** into 40 current task train, 8 current validation, 16 heldout test. Across different skills the same input coordinates can recur under different labels, but later optimizer steps NEVER use previous task labels. After-stage old-task evaluations are read-only and never affect training.
- Each method: exactly **220 optimizer steps ×16 examples ×5 skills =1,100 head optimizer steps and 17,600 current-task label presentations per seed**. AdamW learning rate 0.025, no weight decay, same per-task train states and minibatch RNG. Training never early-stops or selects hyperparameters using fresh validation/test scores. Record validation mastery (2 consecutive 10-step checks >=7/8) without using it to modify training.
- Seven locked arms: naive (one 1,250-parameter task-conditioned head); online_ewc (same head plus 2,500 consolidation floats); protected_updates (same head plus <=75,000 protected Jacobian basis floats); independent_heads (five separate 1,250-parameter heads=6,250, structural retention); multihead_naive (1,024-parameter shared torso +five 66-param task readouts=1,354 total); multihead_ewc (same routed architecture plus 2,048 floats of diagonal old-output Jacobian importance and weighted anchors); multihead_frozen (same routed architecture but torso frozen after skill one). All five routed readouts are actually instantiated from the beginning: 1,354 allocated model parameters at all stages.
- Multihead EWC keeps prior readout weights exactly frozen, but allows and MEASURES shared 1,024-parameter torso updates on every later skill. It computes 16 Jacobian columns using 8 current training states at the end of that task and stores sensitivities and anchor parameters rather than prior labels/examples. Importance coefficient **120**, width 32, fixed steps220 and all other training values LOCKED. The importance method is EWC-inspired sensitivity, NOT a true empirical Fisher estimator.

## Development exposed BEFORE this protocol

Three developmental neural seeds 54301, 54302, 54303; all sources 64/64. Development hyperparameter sweeps: single-head importance 0/15/30/45/60/90/120/180/250; routed importance 0/20/35/50/70/90/120/160/220. Exactly these results informed the predeclared code and thresholds; they are NOT independent confirmation. Final 3-seed heldout correct out of 240: naive154, online_ewc208, protected_updates154, independent_heads240, multihead_naive169, **multihead_ewc231**, multihead_frozen216. Multihead EWC initial acquisition230/240 and final231/240, retained all old readout hashes while actually updating shared torso each later skill. Task xor_5 remains less than perfect (39/48 at final). **20/20 scoped local tests passed** in the isolated runtime; full original repository CI was not run. Development raw 148,176 UTF-8 bytes, SHA256 80f2ef148553cd5138d5e435f4000d212ca77bc6a18ee889ee41664109755fce.

## Untouched fresh study and falsifiable gates

Fresh native training seeds **54401, 54402, 54403, 54404, 54405**, none from development. Five independently pretrained sources each feed seven methods; within-seed method and skill results are correlated. Each arm scores **5 seeds ×5 skills ×16 final heldout =400 possible final predictions**, not 400 independent model replications. Do not replace failed seeds or cases.

1. Native source prerequisite PASS only if >=4/5 original source models are 64/64 on finite source truth and unchanged native source fingerprints after all arms.
2. Primary routed consolidated method PASS only if multihead_ewc is >=**360/400** final heldout correct, >=**60** better than multihead_naive and >=**20** better than multihead_frozen. A missed conjunct makes the primary gate FAIL.
3. Acquisition PASS only if multihead_ewc immediately after each skill achieves summed >=**360/400**, and >=**4/5** independent seeds individually achieve >=**70/80** immediate acquisition heldout. Old tasks cannot be protected by refusing to learn new ones.
4. Retention PASS only if >=**23/25** per-seed per-skill final scores drop by at most one out of16 from immediate acquisition, and overall summed acquisition-minus-final heldout correct <=**8/400**. Net negative forgetting (later skill improvements) is allowed, but report full per-stage matrices. All prior routed readout weight fingerprints must be exact matches after every new skill.
5. Shared plasticity PASS only if on >=**4/5** seeds the multihead_ewc common torso changes >1e-4 L2 at EACH stage 2–5, while multihead_frozen shows EXACT ZERO common-torso movement after stage1. Frozen readouts do not by themselves establish shared learning.
6. Capacity PASS only if counting all five routed heads (1,354 float32 weights) PLUS 2,048 float32 consolidation values =**3,402 persistent floats**, below the 6,250 independent-head parameters, excluding the common frozen source. Report optimizer state and stored protection memory separately; task readout growth means capacity is not constant per skill.
7. CPU efficiency PASS only if aggregate multihead_ewc / multihead_naive PROCESS CPU training seconds <=**2.0×** across the same five seeds. Both get the same 17,600 train-label presentations/seed; EWC additionally does 16 current output-Jacobian backward columns each skill. Equal labels do not imply equal compute.
8. Report ALL seven arms and their successes/failures, all skill scores after EVERY stage, optimizer and label counts, memory and parameter counts, native source accuracy, and whether old-task labels were replayed. Do not hide prior projected-gradient failures or independent-head 5x capacity. Test-source readout and source weight fingerprints.
9. Fixed 220 steps per task do NOT establish lower marginal learning cost. Report first validation mastery step as a diagnostic but never use it to stop training; no claim of language understanding, new primitive invention, or guaranteed zero forgetting across domains.
10. Publish lossless complete raw JSON, SHA256, dated PASS/FAIL adjudication and exact Git blob verification. Minimum **20/20** local V28 tests before fresh run; full original GitHub CI must be reported honestly, never assumed. Reserved reruns are replays, not fresh replication.

## Immutable source Git blob IDs

- mentra/neural_continual.py = **a9edd342783de8e05ada0c523f08c3ff619f943e**
- tests/test_neural_continual.py = **648ea4e1b76c0172608ac9f09c4490bdec10e495**
- mentra/model.py = **ccd3fa1e626a4438bfa4b4417a3b61a0608731ed**
- mentra/neural_concept_bridge.py = **7d2082dd7660aa1275960b69fd4798e6b71ba518**

Before scoring fresh seeds, commit/read back this protocol, verify 4/4 source/test native Git hashes on PR #26, rerun all scoped tests, and check branch state. Then execute: OMP_NUM_THREADS=2 PYTHONPATH=. python -m mentra.neural_continual --phase fresh --output docs/research/V28_FRESH_RAW.json. No after-results modifications of protocol/code/seed set. PR remains draft/unmerged; no Foundation threshold changes.
