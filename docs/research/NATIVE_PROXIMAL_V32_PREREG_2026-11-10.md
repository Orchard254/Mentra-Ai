# Mentra V32 — five-skill proximal consolidation prospective protocol

**2026-11-10. PRE-REGISTER BEFORE FRESH TRAINING.** This protocol and original executable source/test Git blob hashes must be committed to draft PR #26 and read back before any fresh-seed training. The earlier V28, V29, V30 and V31 observations and V32 development seeds have been fully inspected and are **not independent V32 confirmation**. The original Foundation V1 threshold blob and prior negative verdicts remain untouched.

## Question and prespecified arms

Does a *decoupled proximal* restoration of shared neural torso weights, using only online importance and weighted anchor values from previous task's output-logit Jacobians, improve subsequent five-skill retention and learning compared to **identically-sized** original EWC? All arms use same native frozen source/model, external task IDs, manually authored six-bit tasks (`xor_2`, `and_3`, `or_4`, `xor_5`, `nand_2`), random seed-only 40/8/16 task-specific splits, 220 AdamW steps×16 labels per current task, learning rate 0.025, and task readouts frozen at completion. Each seed independently trains one native MentraLM source 80 steps×32 labeled presentations before freezing. No previous target-task labeled examples are ever replayed in a later task optimizer. Native transformer never receives new task gradient updates.

Five *prelocked* arms:
1. `ewc_baseline`: same original V28 shared-torso online penalty with first 8 current-task training states, strength 120.
2. `prox_quarter`: current-task-only AdamW gradient + proximal shared torso adjustment at scale 0.25.
3. `prox_one`: same, scale 1.0.
4. `prox_four`: same, scale **4.0**; PRIMARY candidate because development gave the best retention/coverage tradeoff.
5. `prox_diverse`: scale 1.0 plus V30's greedy feature-diverse eight current-task states for importance; SECONDARY candidate (higher current-task sample-selection overhead).

Each importance update retains exactly **two 1,024-float32 vectors** (importance, importance-weighted anchor); total head/torso/readout weight allocation exactly **1,354 parameters**, including all five heads allocated at initialization, for EVERY arm. No old raw labeled rows retained. Source transformer (~8,232 parameters) is an additional common frozen cost, not included in the 1,354 comparison. Full 64-state source feature bank is precomputed without target teacher labels, an artificial finite-world advantage. Report transient Adam optimizer state and extra Jacobian CPU separately.

## Examined exploratory results; fixed thresholds selected before fresh data

Development seeds **55201–55205**: five native sources all 64/64. EWC baseline final **360/400**, net forgotten18; prox scale0.25 **363**, lost30; scale1 **356**, lost34; **scale4 369**, lost17; scale1+diverse8 **369**, lost19. Strong proximal variant wins 3/5 paired seeds, but two seeds regress. Development data SHA256 `1ebcc07db338b7fb9cfd5ec25203e2373bff496a65de259381e168f44661f632` (145,200 bytes). V31 gradient sign conflict changes were separately development-negative; they are NOT candidates for this fresh evaluation. Unit tests **12/12** V32; broader V28/V30/V31/V32 scoped suite **60/60**. Full original repo CI not verified.

## New reserved seeds, number of independent units, fixed gates

Only fresh native training seeds **55301, 55302, 55303, 55304, 55305**, once each, all five arms with identical source features and per-task split. Five independent neural foundation sources; arm outcomes share source and many within-seed task labels. For each arm 5 seeds×5 skills×16 untouched heldout states = **400 possible** correct predictions, not 400 independent model replicates. No seed substitutions or dropping failed skill stages.

1. **Neural prerequisite:** >=4/5 native sources 64/64; all source hashes unchanged for all methods; old completed readouts byte-identical after each later task; no previous labeled task examples replayed in later optimizers, all arms five tasks×220 steps×16 current labels, one source per seed.
2. **PRIMARY `prox_four` improvement gate:** final correct >=**370/400**, >=**+6** more correct than matched EWC first8 baseline, no more net acquisition-to-final forgetting than baseline, and strictly higher final correct on >=**3/5** independent paired seeds. ANY failed conjunct means **NO_CONFIRMED_PROXIMAL_ADVANTAGE**.
3. **SECONDARY `prox_diverse` gate:** final >=**370/400**, >=**+6** more correct than EWC baseline, no more net forgetting than EWC, and wins >=**3/5** paired seeds. Otherwise NO_CONFIRMED_DIVERSE_PROXIMAL_ADVANTAGE.
4. **Strict retention/plasticity:** primary `prox_four` immediate acquisition >=**370/400**, net forgotten <=**8**, and >=**23/25** per-seed-per-skill acquisition-to-final deltas <=1. Separately identify any unmastered skills; **high final accuracy does not by itself imply zero forgetting**. This gate fails if any conjunct fails, independently of primary improvement gate.
5. **Old/new knowledge:** every older skill's readout hashes remain fixed; shared neural torso moves L2>1e-8 on skills two through five for >=4/5 fresh seeds. ALL 5 arms preserve the same exact 1,354 weight slots and 2,048 memory floats. The model updates a small shared neural torso, NOT original MentraLM transformer weights, and relies on human-specified task routing.
6. **Equal evidence and measured compute:** every arm pays 1,100 head optimizer steps /17,600 current training-label presentations per seed. No previous labeled row rehearsal. Primary prox_four total (training + Jacobian) CPU process time <=**1.30×** EWC baseline, and secondary prox_diverse <=1.30× baseline, measured on same local CPU/runtime. Report both training and sensitivity costs, not just label budget.
7. **All five arms and seed-by-seed errors** must be scored, including 0.25/1.0 underperformers and cases of net forgetting or skill nonacquisition. Complete raw per-seed/per-stage training, val, heldout, costs and model/fingerprint audits; evidence as a SHA-256-verifiable archive. Any rerun of fresh seeds is a replay and not another independent confirmation.
8. **No claimed broader breakthrough:** still five hand-engineered Boolean skills, explicit supervised task routing, frozen original transformer source, additional readouts and consolidation memory, fixed steps so no declining marginal training effort. The study cannot certify perpetual learning, zero forgetting, real language relationships, novel operators or native-transformer shared-weight continual learning.

## Original exact Git blob SHA-1 locks — REQUIRED remote readback

- `mentra/proximal_consolidation.py`: `6fee866c552d5e98478856846626c72ede7a5e6a`
- `tests/test_proximal_consolidation.py`: `31f3432cf83e990e144e425e3bc0ed48157fe32f`
- `mentra/neural_continual.py`: `a9edd342783de8e05ada0c523f08c3ff619f943e`
- `mentra/model.py`: `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`
- `mentra/neural_concept_bridge.py`: `7d2082dd7660aa1275960b69fd4798e6b71ba518`
- `mentra/importance_coverage.py`: `93bca3a8e311b9e11af5e1a4384ad009957971c4`

## Strict operation ordering

Commit code, tests, development note and this locked preregistration to PR #26. Verify remote HEAD and all SIX locked code blob SHA-1 values plus prereg hash before fresh test. Re-run all **60/60** available scoped local tests, including 12 V32 and V28/V30/V31; original complete GitHub Actions CI is not claimed. **Only then** score seeds 55301–55305 **exactly once** using `OMP_NUM_THREADS=2 PYTHONPATH=. python -m mentra.proximal_consolidation --phase fresh --output docs/research/V32_FRESH_RAW.json`. Report every PASS/FAIL regardless of negative results. Do not modify frozen Foundation V1 thresholds, prior experiment outcomes, or PR base; leave PR #26 draft/unmerged.
