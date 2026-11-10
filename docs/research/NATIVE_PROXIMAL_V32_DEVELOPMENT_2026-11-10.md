# Mentra V32 — decoupled proximal shared-neural consolidation (development-only)

**2026-11-10. EXPLORATORY, NOT FRESH EVIDENCE.** V31's coordinate gradient sign protection failed to improve the original online consolidation. V32 tests a different approach: keep Adam's new-task gradient moments independent of the stored earlier-skill importance, then apply a per-coordinate proximal adjustment to the **same shared torso** immediately after each new-task Adam step. The existing 2,048-float importance/anchor state is retained; no older task examples or target labels are replayed.

## Mechanical intervention and exact experimental controls

For shared parameter `w`, old-task importance `I >= 0` and importance-weighted anchor `a`, after current-task-only Adam's proposed `w_adam`, apply:

`w_next = (w_adam + 2*LR*strength*scale*I*a)/(1 + 2*LR*strength*scale*I)`.

This is a proximal map for a diagonal quadratic functional-sensitivity penalty under a unit parameter metric. It cannot guarantee old-task function preservation because sensitivities were computed at earlier weights and neural functions are nonlinear. A zero-importance coordinate is unmodified; new readout weights are updated normally. Proximal scale options were `0.25, 1.0, 4.0`; a fourth option combines `1.0` with V30's diverse-eight input selection. **No difference in model parameter count, importance/anchor memory, train/validation/heldout split, task order or training steps** from the V28 first8 EWC baseline.

Each arm uses a gradient-trained **native MentraLM** OR source frozen after 80 steps×32 labels; each later target skill learns an updated shared 1,024-parameter neural torso and task-specific 66-parameter readout, with 5 predetermined, explicitly routed 6-bit Boolean tasks. Training exactly 220 AdamW steps×16 CURRENT-task labeled examples per skill; 40 current-task train, 8 validation and 16 heldout per task, all seed-only disjoint within task. Five readouts allocated at initialization; old completed readout parameters are frozen. One trained source/model per seed feeds all paired arms. Fixed shared/head total **1,354** parameters, additional **2,048** float32 importance/anchor values; no previous task labels revisited during optimizer updates. This is a research model, not training shared native transformer layers.

**Development seeds 55201–55205 (independent of earlier studies and all reserved fresh seeds):** all five native source models scored 64/64. New V32 unit suite **12/12** and all scoped V28/V30/V31/V32 tests **60/60** pass. Exact V30 original first8 baseline per-stage scores reproduced with prior development identity seed 54701. Original full-repository GitHub CI not run.

| Method | Immediate acquisition /400 | Final /400 | Net lost | Per-seed final |
|---|---:|---:|---:|---|
| Original EWC baseline | 378 | 360 | 18 | 76,66,76,69,73 |
| Proximal scale 0.25 | 393 | 363 | 30 | 72,71,74,71,75 |
| Proximal scale 1.0 | 390 | 356 | 34 | 74,66,75,68,73 |
| **Proximal scale 4.0** | 386 | **369** | **17** | 78,72,74,73,72 |
| Proximal scale 1.0 + diverse8 | 388 | **369** | 19 | 77,73,73,73,73 |

Proximal scale4 won in 3/5 independent matched seeds (+2,+6,-2,+4,-1). Total improvement **+9** final correct with a modest reduction in net lost (18→17); still not perfect five-skill retention. Diverse option had identical final aggregate but net forgetting *increased* slightly. It is incorrect to call either result a breakthrough or a confirmed advantage without fresh replication.

Measured development training CPU across five native-seed pairs: original EWC ~5.47s, scale4 ~5.00s and diverse ~4.94s (unblinded same-process timing, not hardware-normalized). Proximal updates cost additional arithmetic; no proof of falling marginal optimizer steps/examples (fixed 220 steps per skill). Old-task function identity and new skill detection remain unsolved.

**Raw development:** `V32_DEVELOPMENT_RAW.json` (145,200 UTF-8 bytes; SHA256 `1ebcc07db338b7fb9cfd5ec25203e2373bff496a65de259381e168f44661f632`). Distinct fresh seeds **55301–55305** proposed for preregistration; do not evaluate before committing protocol/code hashes. Preserve all frozen Foundation and V28–V30 findings, leave PR #26 draft/unmerged.
