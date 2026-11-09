# Mentra V2: CPU meta-learning trial — engineering preflight (not authorized)

Date: 2026-11-09  
Branch: `research/architecture-reuse-feasibility-2026-11-09`  
Scope: new **Stage A** exploratory *rule-family zero-shot transfer* experiment; does not alter frozen Foundation V1.

## Implemented and locally tested

`mentra/relation_study_v2_trial.py` provides a deterministic training-only source-case key sampler; exact canonical law checks; immutable planned study/grid, independent exploratory shuffle seeds (5201–5205); full-cost bookkeeping; an always-closed training gate; a complete **development-only** scoring function that refuses missing, duplicate, reserved, source-only or malformed predictions.

The sampler produces **10,368 distinct source cases per epoch**. With the proposed batch 64 and 8 epochs, that is **82,944 example presentations** and **1,296 optimizer steps** per neural training arm and seed, *if* authorized and executed later. These figures are a budget projection, **NOT** observed computational cost or historical training. Model parameter size 16,588 is an exact earlier CPU inference check, not a performance result.

Development's 1,536 cases are partitioned into:
- familiar presentation: g0/g1 = 768 cases;
- new presentation: h0/h1 = 768 cases.

Both also have 3-demo and 6-demo strata (768 cases each). The scorer rejects incomplete results and cannot silently report only the easier portion. All terminal test keys remain **public reserved, not sealed or confirmatory**. They must not be scored for go/no-go decisions.

Proposed arms are (1) a shared 16,588-parameter relational student with source-rule pretraining, (2) the same architecture trained with a *future formally specified* label-scrambling negative control, (3) a random untrained reference, (4) an exact non-neural algebraic oracle and (5) a copy-last-example trivial control. These are arm names in a **proposal**, not implemented trainers or experimental results. The label-scrambling mechanism, optimizer, learning rate, stopping rule and matched unrelated/source training baseline **still need preregistration** before any optimizer steps. Calling `start_training(...)` raises `OWNER_APPROVAL_AND_SEPARATE_STUDY_PROTOCOL_REQUIRED` even if passed an earlier Foundation owner token. No training authorization is inferred from workflow flags, environment variables, or these documents.

Zero-shot accuracy for unfamiliar coefficient pairs is **not** evidence of lifelong learning. Stage B (new-skill parameter updates, zero old-data rehearsal, repeated retention tests, marginal and cumulative costs, multiple held-out families) needs an **independent later protocol and owner gate**, not a reinterpretation of Stage A.

## Verification and provenance

On the isolated mounted research workspace, `PYTHONPATH=. python -m unittest discover -s tests -v` passed **45/45** local tests (Python 3.13.5, torch 2.10.0+cpu). This includes 12 new static study/score integrity tests, on top of the previously passed 33-targeted-test source set. Full original Foundation suite was not checked out/run. The three newly added files' Git blob SHA-1 values were explicitly matched against the exact tested local source. New scorer tests are **synthetic fixtures**, not neural inference accuracy. No optimizer, backpropagation, checkpoint, test-set access, or new neural learning run.

The research-only GitHub Actions workflow remains **manual dispatch** because the account is out of Actions credits; no run was requested.

## Research validity conditions before GO

1. Independently custody a **real private terminal sample** and commit its digest before looking at results. The 20 current `public_reserved` shapes are not a seal.
2. Specify the loss, optimizer, LR, parameter initialization, source and control curricula, exact stopping and selection rules, seed groups, training/evaluation data hashes and cost reporting in a separately owner-approved protocol. In particular the shuffled-target arm must have meaningful matching compute and a documented corruption mechanism.
3. Implement a provenance guard at the *actual optimizer boundary*: training batches cannot include development or old-skill rows by an altered label, recomputed from tensor contents where applicable.
4. Stage A must separately report known/new-layout accuracy, per-demo-count accuracy, chance/trivial/analytic controls, within-seed uncertainty, examples/optimizer steps, screening and validation costs, and any seed censoring.
5. Only after Stage A results: design Stage B with a replay-free five-skill retention chain, measure old-skill accuracy after every addition, and compare source-trained versus random/unrelated learned bases. Do not claim "less learning cost" from a single zero-shot score.
6. Do not modify `benchmarks/foundation_v1_thresholds.json` or bypass `mentra/foundation_harness.py::verify_authorization`.

**Current decision: GO for code/design review; NO-GO for optimizer execution, lifelong-learning claims, Foundation certification or merge until separate authorization and protocol readiness.**

## 2026-11-09 follow-on: exact batch feasibility repair and measured no-gradient controls

The first training-only proposal used a flat shuffle of 3-demo and 6-demo cases; direct slicing into batch-size 64 would construct mixed-length samples incompatible with the present rectangular tensor interface. Fixed in `planned_epoch` and the new `planned_batches`: each demo count has 5,184 distinct source rows, divisible by 64 into **81 homogeneous batches**; these 162 batches are then shuffled at batch level with a deterministic seed/epoch salt. Neither sample inclusion nor the proposed 1,296 steps/8 epochs changes. Source and shuffled-target arms must consume the same order for matched seed/epoch. One new batch-integrity test covers counts, exact membership, determinism and cross-seed variation.

Added `mentra/relation_study_v2_controls.py` for **training-free** controls:
- Seeded within-stratum permutation of query targets only, preserving all eight geometry-by-demo-count target histograms (exactly 108 examples per target class in each stratum), with a fixed label per train case across epochs. This is not a globally invertible relabeling. It never changes examples, query inputs, seed, or ordering. Seed 5201 matches the original target by coincidence for 886/10,368 cases (8.55%); seed 5202 for 891/10,368 (8.59%).
- Full-grid read-only development shortcuts, on **selection only**: analytic relation solver **1,536/1,536**; copy-last demonstration output **240/1,536** (180/768 familiar versus 60/768 new layouts); most frequent demonstration output **207/1,536**; fixed symbol zero **128/1,536**. An exact training-signature dictionary has **0% coverage**, abstaining on all 1,536 selection prompts; this is *not* 0% conditional accuracy. These are not neural results.

The strong copy-last score on familiar layouts (23.44%) is a measurable shortcut risk, requiring separately reported familiar/new layout performance and performance against the strongest trivial control. The source-trained arm must beat a *paired* shuffled-target arm under identical initialization, sample order, optimizer settings and update budget before any evidence of useful relationship learning can be inferred. The shuffled-target arm is a negative control, **not** a replacement for the still-missing matched unrelated-pretraining representation arm.

After both additions the isolated local research suite ran **51/51 tests PASSED** with zero optimizer steps. Latest source/test files match the exact Git blobs locally executed. Original Foundation test suite is not claimed as run. GitHub Actions remains manual-only, and no training or public reserved evaluation was performed.
