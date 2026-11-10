# Mentra V29 — bounded shared-plasticity, reuse, and adaptive-budget development

**2026-11-11. Development-only negative/mixed milestone; no breakthrough.** V28's prospective fresh-seed verdict remains unchanged. V29 uses development seeds `54501`, `54502`, `54503` only. Reserved `54601`–`54605` are blocked in the implementation and not run. PR #26 must stay draft/unmerged.

## Method and controlled comparisons

The original repo's V28 native architecture and routed neural model are the reference: a source MentraLM learns teacher-provided OR(bit0,bit1), then freezes. Five later skills are XOR(bit2), AND(bit3), OR(bit4), XOR(bit5), NAND(bit2) composed with the source concept. These are four provided Boolean operation families, not discovered rules. Each skill has 40 current-task labeled training states, 8 validation states, and 16 held-out states, selected from 64 without label-based splitting. There is a 1,024-parameter shared trainable torso and five 66-parameter task readouts; completed readouts freeze, while the torso updates on later tasks. All 64 unlabeled coordinates may be cached in a feature bank. No old-task labeled examples enter later optimizer losses.

Seven arms keep the same routed neural capacity: pretrained naive; pretrained online diagonal output-Jacobian consolidation (V28-like); pretrained EWC plus weighted trust projection; pretrained EWC with conservative current-task validation/40-state training mastery early stop; randomly initialized untrained-source features plus EWC; reuse-disabled raw-bit-only features plus EWC; and a frozen-torso control after skill one. Memory cost of EWC and trust is two 1,024-element float arrays. The trust radius was revised during development from nonbinding 0.16 to 0.02; a projection bug affecting zero-importance coordinates was fixed before the final three-seed run. The adaptive stopping criterion was tightened during development from 2 consecutive >=7/8 checks to 3 consecutive 8/8 checks with >=39/40 current training mastery. These pilot changes invalidate any characterization of these three seeds as pristine confirmation.

## Actual local result (three development seeds, 240 possible heldout answers per arm)

| Arm | Immediate | Final | Net loss | Downstream optimizer steps | Timed downstream CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained naive | 234 | 184 | 50 | 3,300 | 3.005 |
| Pretrained EWC | 230 | **225** | 5 | 3,300 | 4.013 |
| Pretrained EWC + trust bound | 231 | 224 | 7 | 3,300 | 4.163 |
| Pretrained EWC + conservative early stop | 227 | 220 | 7 | **1,690** | **1.992** |
| Scratch untrained native feature bank + EWC | 217 | 215 | 2 | 3,300 | 4.093 |
| Reuse-disabled: raw bits only + EWC | 226 | **225** | 1 | 3,300 | 3.889 |
| Frozen shared torso after skill one | 206 | 206 | 0 | 3,300 | 2.738 |

- Adaptive stopping cut downstream optimizer steps by **48.79%** relative to fixed EWC (1,690 vs 3,300), but lost 5 additional final correct answers. Its 220/240 result does not prove a better joint accuracy/cost frontier, and per-stage costs are not monotonically decreasing.
- Weighted trust projection did not improve accuracy or retention compared with same-capacity EWC. Ordinary EWC yielded 225/240; trust yielded 224/240, including a four-answer loss for seed 54503. Pretrained EWC itself lost two old answers on each of seeds 54501 and 54503; strict no-forgetting is not achieved.
- The raw-bit-only control tied pretrained EWC at 225/240, while untrained random native features achieved 215/240. Because all arms retain complete raw bits and task IDs, **no positive causal reuse advantage is established over the strong reuse-disabled baseline**. The native source's perfect 64/64 finite truth scores do not establish transfer advantage.
- The original AGENT/native source remains frozen after its 80-step supervised source stage. Retention here is *shared torso* retention; none of the native pretrained Transformer parameters change during downstream skills.

## Cost, limitations, integrity

All three source models reached 64/64 on the six-bit OR source task. Each uses 80 optimizer steps, 48 distinct labeled source examples, 2,560 source label presentations and 8,232 Transformer parameters. Total source cost across the study: 240 optimizer steps and 7,680 label presentations, plus 1.538 CPU process seconds of timed source training. Each fixed-budget arm incurs 3,300 downstream optimizer steps, 52,800 label presentations; adaptive incurs 1,690 and 27,040. Across seven arms and shared source training: **21,730** optimizer steps and **351,520** supervised label presentations. Each arm additionally uses 600 distinct task-and-state training labels across seeds, plus validation, and 240 heldout label reads per seed accumulated over all five stage evaluations (720 per arm for three seeds). Validation and heldout labels never enter gradient losses. CPU process timings exclude parts of feature construction, inference, and some Jacobian/auditing overhead; report total cost separately from downstream-only comparisons.

The local runtime was Python 3.13.5 / PyTorch 2.10.0+cpu, two Torch threads. The current available sandbox had no Git checkout and GitHub was reachable only by its authenticated connector, so the necessary native source and routed V28 dependency paths were reconstructed locally from live repository code. They had the same relevant architectures/operations but were **not byte-for-byte verified against complete upstream files**. This is an important reproducibility limitation. The new V29 module itself was tested locally; the complete original 171-test repository suite and GitHub Actions were **not run**.

**Focused local tests: 10/10 pass**, including split invariants, a protected-seed barrier, frozen source checks, no-old-label gradient instrumentation, frozen-readout verification, zero-weight protection, and a deliberately injected forgetting failure plus clean passing control. Raw development JSON SHA256: `23b71e52362986099ee2b63d31f84230b856eb5689c5f589059a7bb8b6c74f07`. Raw result size ~169 kB; keep it in the local evidence archive, with a compact seed/arm summary for GitHub.

## Verdict and next gate

This is exploratory evidence that a current-task conservative stop can reduce optimizer work but may reduce heldout quality. The experiment **does not meet** strict no-forgetting, decreasing per-skill marginal learning cost, or causal positive pretrained transfer versus the best raw-only control, and does not test autonomous rule discovery. A future sealed evaluation must be independently preregistered after an untouched method is selected; do not treat another replay of these development seeds as replication. Investigate why raw bits dominate and where feature-derived transfer changes optimization; avoid new complexity until the failed causal control is understood.
