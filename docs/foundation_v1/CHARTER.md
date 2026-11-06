# Foundation V1 — Charter (2026-11-06)

**Owner directive:** This foundation phase replaces V0.47 as the next job. V0.46 already has a final a2 report; its formal primary result is **INCONCLUSIVE_PRETRAIN**. No past verdict or checkpoint is rewritten.

**Goal:** A new skill must be mastered without losing old skills; subsequent skills must become cheaper in examples, optimizer updates, trainable-parameter exposure and measured time. Report marginal phase costs and separately the cumulative investment, including any one-off pretraining. A one-skill transfer win is insufficient.

**Breakthrough definition:** On a fixed, *non-cherry-picked* first-five-skill chain drawn from two rule families, at least 8 of 10 fresh confirmation seeds must master and retain all five skills and independently pass the terminal sealed diagnostics; every later skill S02–S05 must beat its same-architecture paired scratch control on all resource/time dimensions in at least 8 of 10 matched seeds; cumulative investments must also pass the predeclared 0.80 cost ratios in at least 8 of 10 pairs. Details, numerical gates and censor handling are frozen in `benchmarks/foundation_v1_thresholds.json`. The extension S06–S10 tests durability but cannot rescue a failed five-skill primary gate.

**Science boundary:** These are deliberately *cue-supported synthetic next-symbol* skills, with 12 symbols and a 256-way prediction target. No claim of semantic language understanding or uncued period discovery. A smaller amount of training work is not evidence of improved wall time without wall-time measurement. Frozen parameters count as zero per-stage trainable slots, but one-time base cost remains cumulative. Apparent mastery of held-out starting tuples in a finite recurrence is not proof of novel transitions.

**Safety/provenance:** Scratch models only; reuse `mentra.model.MentraLM` exactly (254,592 parameters, 64 context); CPU. Do not load, save, replace, promote or touch V0.3/V0.36/other research weights. Existing locked protocols and historical adjudications remain intact. This job performs only a zero-optimizer harness self-test, then stops for owner approval before any naive baseline.
