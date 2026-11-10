# Mentra V28 — five sequential neural skills, developmental evidence

**2026-11-10. Development only; NOT fresh or confirmation.** Research branch for draft PR #26. This experiment moves from the V17–V27 finite symbolic correction layer toward **shared trainable neural weights across sequential skills**. The existing native MentraLM transformer is first gradient-trained on a source OR concept and then frozen. A smaller, genuinely trainable PyTorch representation learns five later classification skills in sequence. Never conflate the new shared head with updating native MentraLM transformer weights itself.

## Training and experimental controls

Five explicitly routed, hand-authored tasks, in order: `xor_2, and_3, or_4, xor_5, nand_2` (four distinct logical families). Each uses the six observed input bits and the truth of OR(bit0,bit1) as part of the target. Task identity is supplied externally; the learner is not discovering which task is being asked. The native frozen source provides 24 trained transformer hidden features, a learned source probability and six raw input bits (31 total). The full 64-state unlabeled feature bank is computed once. Per skill, seed-only random partition: **40 current-task training states, 8 current-task validation states, 16 disjoint heldout states**. Different skills may reuse the same coordinates under *different* task labels; **old task labels are never replayed during subsequent gradient updates**.

All methods train for exactly **220 AdamW optimizer steps ×16 current-task labels per step ×five skills = 1,100 steps /17,600 supervised training presentations per seed per arm**; same partitions, task order, minibatch RNG, learning rate 0.025 and current-task labels. Native source costs another 80 steps ×32 =2,560 source presentations per seed, common to all arms. No early stopping or heldout-based hyperparameter/seed selection in fresh phase.

Seven controls:
- `naive`: one 1,250-parameter task-conditioned shared neural head, all weights overwritten sequentially.
- `online_ewc`: identical shared head, output-Jacobian diagonal importance and weighted previous-parameter anchors stored online; 2,500 additional float memory values. This is **EWC-inspired sensitivity consolidation**, not an exact empirical Fisher estimator.
- `protected_updates`: identical shared head, project actual adaptive-optimizer updates away from up to 12 newly retained old-output Jacobian directions per task (75,000 additional floats after five tasks). This approach could fail due to nonlinear drift.
- `independent_heads`: five entirely independent trained 1,250-parameter heads, 6,250 neural parameters; perfect retention by structural isolation, NOT shared learning.
- `multihead_naive`: common 1,024-parameter trainable feature extractor and five 66-parameter task readouts, 1,354 neural parameters; previous readouts frozen but the common extractor continues changing without protection.
- `multihead_ewc`: same exact 1,354-parameter routed architecture and 220-step/task budget, but consolidation **on the shared extractor**; +2,048 float importance/anchor memory (8 KiB float32). Prior readouts are frozen; the common extractor continues receiving gradient updates every skill.
- `multihead_frozen`: same routed architecture, common extractor stopped after skill 1; later skills learn only 66-param readouts. This proves how much later mastery comes from freezing rather than genuinely updating a shared representation.

The routed architecture instantiates all five readouts at initialization, so its actual model has 1,354 parameters from the start; reporting only active/deployed readouts would undercount allocated memory. The full native transformer is a common frozen extra cost, excluded only from comparisons that share it.

## Results actually run (development seeds 54301–54303)

All **3/3 native MentraLM sources achieved 64/64** on the finite six-bit source task. The new V28 scoped test suite is **20/20 passing** on local CPU, including no prior-label replay during new-task gradient updates, exact frozen readout weights, actual shared extractor updates, comparable label budgets, deterministic partition independence and parameter/memory accounting. Full original repository checkout/CI has NOT been run.

Each arm has 3 seeds ×5 skills ×16 heldout examples = **240 possible final heldout predictions**:

| Learner | Accuracy at acquisition (sum of each just-learned skill) | Final heldout correct | Net forgotten (acquisition − final) | Model parameters | Additional stored float values |
|---|---:|---:|---:|---:|---:|
| Naive shared head | 235/240 | 154/240 | 81 | 1,250 | 0 |
| Shared-head online consolidation | 211/240 | 208/240 | 3 | 1,250 | 2,500 |
| Protected shared updates | 238/240 | 154/240 | 84 | 1,250 | 75,000 |
| Five independent heads | 240/240 | 240/240 | 0 | 6,250 | 0 |
| Multihead naive | 240/240 | 169/240 | 71 | 1,354 | 0 |
| **Multihead shared consolidation** | **230/240** | **231/240** | **−1 (some later improvement)** | **1,354** | **2,048** |
| Multihead frozen extractor | 216/240 | 216/240 | 0 | 1,354 | 0 |

On the multihead consolidated method, each of the five prior readouts' model weight fingerprints stayed stable and the **1,024-parameter shared extractor changed on all later tasks**. Its final heldout correct by task was [48,48,48,39,48] across 3 seeds, so the second XOR skill still presents an acquisition bottleneck. Improved task performance after later training can make net forgetting *negative*; that is not 100% mastery or proof of a universal no-forgetting guarantee. The current model relies on explicit skill routing and new 66-parameter readout per skill, making **1354+2048=3402** persistent float values, versus 6,250 independent neural model parameters (common source excluded).

Consolidation strength was **tuned in development only**: single-head importance strength sweep (0,15,30,45,60,90,120,180,250) and routed strength sweep (0,20,35,50,70,90,120,160,220), with 120 chosen for the next sealed experiment. These inspections invalidate any claim that development data is fresh. The 220-step training cap and all architecture details are frozen from this point onward.

## Cost limits and scientific interpretation

All arms pay equal current training *label presentations*, but consolidation also calculates 16 output-Jacobian gradient columns after each skill and stores importance arrays; protected updates carry much more memory and projection cost. Across these three development seeds, cumulative routed training CPU process time was approximately 2.548 s (naive), 3.214 s (consolidated), 2.408 s (frozen). These are unblinded local CPU observations, not a normalized hardware efficiency proof. Holdout and validation labels are read **for evaluation only**, not used for new-task optimizer updates. The experiment fixes **220 steps per skill**, so it does NOT establish a decreasing number of steps or examples required for later skills.

**Complete local development JSON:** 148,176 UTF-8 bytes, SHA-256 `80f2ef148553cd5138d5e435f4000d212ca77bc6a18ee889ee41664109755fce`. The raw JSON is not claimed to have been uploaded to GitHub. The exact code and tests committed:
- `mentra/neural_continual.py` Git blob `a9edd342783de8e05ada0c523f08c3ff619f943e`
- `tests/test_neural_continual.py` Git blob `648ea4e1b76c0172608ac9f09c4490bdec10e495`
- Original `mentra/model.py` Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`
- Original `mentra/neural_concept_bridge.py` Git blob `7d2082dd7660aa1275960b69fd4798e6b71ba518`

**Next:** preregister five completely unused native-training seeds 54401–54405, strict holdout retention/plasticity, strong identical-architecture naive/frozen baselines, cumulative memory and compute, and exact Git hashes. Then score once and publish all failures. Keep PR #26 draft/unmerged; do not modify Foundation V1 frozen thresholds or V0.45 negative transfer conclusions.
