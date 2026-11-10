# Mentra V31 — coordinate gradient-conflict protection (development-only)

**2026-11-10; NEGATIVE DEVELOPMENT.** The previous V28 EWC-style method protects shared neural weights using the diagonal of current-task output Jacobian sensitivity. V31 asked whether conflict of current-task and importance-weighted parameter-restoration gradients is an appropriate signal for greater or lesser protection. It was NOT helpful in this finite benchmark.

The native MentraLM source was trained by gradient descent then frozen; a **1,024-parameter trainable shared torso and five 66-parameter task-specific readouts** learned five synthetic, explicitly routed six-bit tasks sequentially. The 2,048-float importance/anchor state and the 1,354-parameter model, 220 steps/skill ×16 new-task labels per step, current-task-only Jacobian inputs, and all 40/8/16 splits were identical to V28. No old task labeled rows replayed, and earlier readouts were frozen. All new target task labels are still fixed human-engineered Boolean functions, not natural language.

**New gradient rule:** compute the current-task cross-entropy gradient and the earlier importance/anchor restoration gradient separately, and on each parameter coordinate scale the old gradient according to whether their product is negative (opposition) or positive (alignment). Three predeclared research options: soft (1.2x opposing, 0.8x aligned), strong (1.5x opposing, 0.5x aligned), conflict-only (1x opposing, 0x aligned). Comparison includes exact V28-style EWC baseline and V30 diverse-eight sample baseline. Every arm uses identical shared model size, importance memory, new supervision, split and optimization steps. The relative CPU cost of gradient manipulation is tracked.

**Actual locally executed development seeds:** 55001–55005, five independent native-source pretraining runs. Old EWC code path was checked against original V30 first8 on identity DEVELOPMENT seed 54701; exact task-stage scores matched. All **60/60** scoped local regression tests passed when V28/V30 and V31/V32 suites ran together; new V31 unit suite **14/14**. Initial V31 unit tests had three arithmetic mistakes in their expected correction values and initially FAILED; those test expectations were corrected and the suite re-executed successfully. Full original repository CI remains unverified.

| Method | Acquisition correct /400 | Final correct /400 | Net answers lost | Per-seed final |
|---|---:|---:|---:|---|
| EWC baseline, first 8 states | 390 | **377** | 13 | 73,74,76,77,77 |
| EWC diverse8 | 375 | 374 | **1** | 79,74,72,72,77 |
| Soft conflicting gradients | 385 | 373 | 12 | 72,73,73,77,78 |
| Strong conflicting gradients | 385 | 373 | 12 | 73,74,73,77,76 |
| Conflict-only protection | 377 | **321** | 56 | 62,69,64,58,68 |

**Verdict:** No V31 variant improved final correct coverage over the baseline. Conflict-only was substantially harmful. Diversity reduced net forgetting but reduced new skill acquisition; accuracy/retention tradeoff remains. Do not run fresh V31 seeds on the strength of these negative exploratory findings, and do not claim this sign-of-gradient heuristic reveals causal skill interference. The five development models are the independent units; 400 heldout predictions are correlated.

**Raw local development evidence:** `V31_DEVELOPMENT_RAW.json` (151,798 bytes; SHA256 `65d92b48fbb15b93ef23f0fd482944b65af2bdb80b5b0445c7026d3c4d561733`). The complete raw file is in conversation evidence, not the GitHub repository unless separately uploaded. Full original CI has not been verified. Preserve all earlier V28–V30 verdicts; leave PR #26 draft/unmerged.
