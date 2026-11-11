# Mentra V40 — contrastive causal-risk decoder selection (development only)

**Research verdict: NEGATIVE on adaptive-selection superiority; POSITIVE only on recovering a physical diagnostic bit under strong controlled interventions. Original Mentra breakthrough NOT MET.** Prepared 2026-11-11. Keep PR #26 in draft. No protected V40 or historical evaluation seeds opened.

## Why this study

V39's 8-state sensor BCE selection was inferior to a single strong fixed decoder, especially under intermediate drift or remapping. Worse, a V39-selected model could have lower sensor BCE but worse downstream causal predictions. V40 tests a competing, *causally grounded* selection signal: use a small number of active physical contrasts in the current world rather than judging only fully clamped generic state observations.

A diagnostic probes a current-world target node j with an allowed training context x. The simulated actuator sets all other nodes to known states, lets j evolve naturally, and records its 28-channel sensor observation **without exposing its bit or structural equation**. Then the actuator repeats the same physical settings with j forcibly clamped to 0 and to 1. The closer sensor reference provides a pseudo-outcome for this particular node/context. Both candidate decoders predict j on the natural-response sensor reading; select the one with lower summed contrastive binary log loss. This is a **three-action** comparison, not a free label or a full causal-model evaluation. It depends on a privileged ability to set all seven simulated variables and assumes sensor states are stable enough to compare raw readings.

**Never use heldout causal contexts as diagnostic probes.** The four predeclared node 3–6 probe contexts all come from V36's training partition, independent of the hidden equations and any evaluation labels. Hidden equations and causal heldout outcomes enter only the final post-hoc scoring. The primary selector does not invoke `World.query` directly. The post-hoc query-allocation diagnostic script *does* request ground truth to assess pseudo-label correctness **after** the learner has made its decision; those answers are not used by selection or training.

## Predeclared development setup and full costs

Five new development seeds `56401–56405`; V40's sealed `56501–56505` left unopened. Each seed generates **five new seven-variable worlds**, with four endogenous two-parent Boolean mechanisms per world. Across five seeds, each method/shift is evaluated on **25 worlds ×64 novel composed interventions = 1,600 predictions**. Sensor mapping shifts are related, intermediate, or complete remapping. The generator, causal grammar and topology are synthetic and known to the architecture. The native `MentraLM` Transformer does not train in V40.

- **Original supervised source:** 48 fully labeled seven-bit states per seed (336 directly supplied binary labels), 220 AdamW steps and 49,280 source bit-label presentations. Original 1,735-parameter MLP is frozen and stored. Old world equations are stored immutably, not preserved by shared-neural-weight plasticity.
- **Strong single-model baselines:** one 1,735-parameter MLP fine-tuned from source or initialized fresh using 24, 32, 40 or 44 known-action sensor states, 40 adaptation optimizer steps, plus source cost. Each arm physically pays the exact intervention count it trains on.
- **V39-style sensor BCE selector:** two candidate MLPs trained 40 steps **each** on the same 24 states, compare with eight additional known-action holdout states; **32 actions, 80 adaptation steps**, on top of source cost.
- **V40 causal contrast:** both candidates trained 40 steps **each** on 24 known-action states, then four *partial-target observation queries* plus eight *fully clamped reference actions*; **36 actions (24+4+8), 32 fully known action states/224 known-bit supervision values, four inferred pseudo-bits, 80 adaptation optimizer steps**. The 12 contrast actions are diagnostic, not gradient training examples. Total per-seed optimizer budget is 220+80=300, against 260 for a single decoder. The original world learner's additional causal teacher queries and corresponding frames are counted separately.
- **Oracle best-of-two** uses forbidden full five-world heldout outcomes after the fact to choose between the fixed24 tuned and fresh candidates. This is only a nondeployable diagnostic upper bound **for those two same-24-input models**, not a bound on stronger fixed32/40 models.
- **Guarded V40 option** abstains if contrastive loss difference is less than 0.35, but this value is not a validated threshold. Abstention is scored as zero predictions for the entire shifted world. Report both numerator and coverage; never treat its small accepted set as 1,600/1,600 reliability.

An experimental runner computes all arms using the same deterministic source/world/sensor generators, but each reported arm is billed for only the interventions required by its own policy. Critical bug avoided: the V40 causal policy runs its own action-counter trajectory from 24 known-action frames; it does **not** inherit the random-noise frame counter after other arms have taken extra 20 actions. A regression asserts 36 actual actions for causal contrast.

## Primary corrected five-seed results

| Shift | Contrastive selector /1,600 | Sensor BCE selector /1,600 | Fixed pretrained24 /1,600 | Fixed scratch24 /1,600 | Best tested fixed32 /1,600 |
|---|---:|---:|---:|---:|---:|
| Related drift | **1,473** | 1,473 | 1,473 | 1,427 | **1,558** (pretrained) |
| Intermediate drift | **1,515** | 1,515 | 1,515 | 1,435 | **1,558** (scratch) |
| Complete remapping | **1,352** | **1,525** | 1,287 | **1,525** | **1,559** (scratch) |

On related and intermediate drift, all five contrastive runs chose pretrained; on remap they chose fresh in only **1/5** runs, against **5/5** choices by the cheaper sensor-BCE selector. Across all 15 shift×seed runs the contrastive policy selected the same *trained model* as one of the simple fixed24 baselines: there was **no performance gain** from selecting between two candidates. It uses **36 actions and 80 adaptation steps**, where the matching fixed24 decoder uses **24 actions and 40 steps**. The V40 penalty relative to the best fixed32 is **85/1,600 related**, **43/1,600 intermediate**, and **207/1,600 remap**, while using 20 extra diagnostic actions and 200 extra adaptation steps across five seeds.

Causal contrast itself was physically accurate in this simulator: all **60/60** trial pseudo-labels (5 seeds×3 shift domains×4 node probes) agreed with true outcomes in a post-hoc audit. That accuracy is **not** evidence of representative causal generalization. The learner makes a high-confidence wrong *global* decoder choice based on four locally reliable probes. Because the sensor bit-reconstruction tasks in these worlds are easier than the complete causal equations, “accurately check four points” does not imply “pick a globally better causal model.”

**Total world causal teacher queries (across five seeds):** related contrastive 577 vs best fixed32 576; intermediate 578 vs best fixed32 576; remap 581 vs best fixed32 576. Additionally count 180 diagnostic+calibration actions for contrastive vs 160 fixed32 per shift. No net reduction in *either* action count or optimizer cost.

The coarse guard abstained on four of five seeds for each shift condition, leaving only 256/1,600, 305/1,600, and 251/1,600 total predictions credited for related/intermediate/remap. This is not an adequate model selection policy.

## Post-hoc alternative probe allocations: also negative

After inspecting the primary outcomes, V40 compared four fixed contexts (one per target), eight fixed contexts (two per target), and a disagreement-focused policy that observes four natural outcomes per node and then purchases two reference actions for the largest tune-vs-scratch disagreement within each node. These are **development diagnostics, not a newly sealed confirmation**. They require 36, 48, and 48 total actions per seed respectively (including 24 fitting actions), while maintaining 80 candidate adaptation steps. The physical proxy outcome agreed with hidden world truth on **60/60, 120/120, and 60/60** corresponding diagnostics. Per-seed choices and the full physical observations are in the raw ablation file.

| Shift | Four fixed (36 actions/seed) | Eight fixed (48 actions/seed) | Disagreement-focused (48 actions/seed) | Best fixed32 (32 actions/seed) |
|---|---:|---:|---:|---:|
| Related | 1,473/1,600 | 1,473/1,600 | 1,473/1,600 | **1,558/1,600** |
| Intermediate | **1,515/1,600** | 1,502/1,600 | 1,435/1,600 | **1,558/1,600** |
| Remap | 1,421/1,600 | 1,421/1,600 | **1,515/1,600** | **1,559/1,600** |

The initial fixed-four allocation uses a different deterministic context order than the V40 primary selector, explaining its remap total of 1,421 rather than 1,352; this is **not** a valid independent replication. Disagreement-focused sampling improves one shift type but significantly damages another. Spending twice as many diagnostic observations is not a reliable solution.

## Regression, local runtime and binary evidence

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, two Torch threads. Commands:

```bash
cd /path/to/research-worktree
PYTHONPATH=. OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.causal_contrast_v40 --output v40_development.json
PYTHONPATH=. OMP_NUM_THREADS=2 python scripts/probe_v40_ablation.py --out v40_probe_ablation.json
PYTHONPATH=. OMP_NUM_THREADS=2 python scripts/export_v40_checkpoints.py --directory checkpoints
```

**147/147 focused integrated V32–V40 tests pass** (19 new V40, 128 previous). Tests cover seed protection, heldout-causal-query isolation, no `World.query` access during sensor challenges or blind world induction, exact 24+12 action accounting, the separate sensor-noise trajectory, real shared source fingerprints, identity of old immutable models, and deliberately injected retention, rehearsal and mastery-gate failures. Original full Mentra repository test suite and GitHub Actions were **not** run in this research worktree. Historical native model files here are functional reconstructions from earlier GitHub reading, not guaranteed byte-identical original checkout.

**20 serialized NPZ checkpoints** (5 sources plus 15 V40 chosen neural decoders) are data-only (`allow_pickle=False`). Reconstructing each model's tensors and running 128 predefined sensor inputs yielded **20/20 exact, bit-for-bit identical float tensors and output logits**. Hash-verified checkpoint manifests, full 180-arm-record development JSON, all 45 probe-policy post-hoc runs, source, tests and logs are preserved in the separate evidence archive.

File integrity checksums for local full results:

- Primary corrected raw development JSON SHA256: `ff07251f776181141750f65a1db49b68656905b36baafee96b319913eb4ba5e7`.
- Post-hoc probe allocation JSON SHA256: `0278358e8f1f38881dfe57e05a5b904f4066f8b6c6a9acb5a9fadd001ac5fcdb`.
- Integrated V32–V40 local test output SHA256: `8d32af56b7b3ac7ed94ccdc62f29a3f105c27ffc139aefc51370c43f9f4fbd7b`.
- Machine-readable compact summaries: `docs/research/V40_COMPACT_RESULTS_2026-11-11.json`.

## Research direction and boundaries

V40 falsified the claim that *physically correct, bounded causal challenges automatically make decoder selection superior*. Model-selection uncertainty must be **functional**: does the learned causal mechanism remain identifiable under a wider set of interventions, which claims are underconstrained, and is additional experimental cost worth paying? A next experiment could fit **joint decoder + causal equation uncertainty** and optimize a query policy for downstream mechanism disagreement, not simply sample decoder-bit disagreements. That objective must be compared to single-model action-matched controls, include the cost of both candidate optimization paths, and abstain selectively without misleading zero-coverage “accuracy.”

The original target of five novel skills, genuine shared neural plasticity without forgetting, reusable knowledge, strictly improving task-learning economy, and autonomous rule discovery remains **UNMET**. V40 tests only a small synthetic subset with known variables, a known acyclic causal order and extraordinarily powerful interventions. The sealed V40 seeds `56501–56505` remain unopened. **Do not merge PR #26.**
