# V56: Native pretraining-to-scratch acquisition curves — locked development protocol

**Status:** draft, development-only. This experiment has NOT yet been run with the authentic original native repository dependencies. The 12 local unit tests verify validation/accounting only, not scientific performance. GitHub Actions is unavailable because the account has no credits; the Python offline runner is used instead. Do not evaluate seeds 64801–64805, merge into main, or call a breakthrough.

## Hypothesis and rejection criteria

Earlier V46–V47 work established that factor information was readable from individual pretrained hidden token states while mean pooling often made it hard to learn. V47's action-localized, graph-trained 100-parameter head recovered all factors, **but so did its scratch control**. V47's pretrained arm pays 200 source pretraining steps in addition to 50 new factor steps, so prior work did not demonstrate cheaper total new learning.

**V56 question:** On the same authentic native source modules, with identical factor heads, action-label data, verifier bits, pseudo-anchors and optimizer settings, does the pretrained model acquire five subsequent skills earlier than scratch *in terms of total optimizer updates, CPU work, and requested labels*?

**Prior expectation and stopping rule:** The scratch-repaired model already mastered this narrow grammar by 50 factor updates in previous development results. Therefore any pretrained advantage at equal factor updates will probably **fail** to beat scratch when the 200 source steps are charged. A negative result is not a bug; it is a reason to stop using this grammar as evidence of lifelong-learning efficiency. Do not change checkpoint selection or training settings to obtain a positive result.

## Locked design

- **Historical repeatedly reused development seeds only:** 64701, 64702, 64703. No protected seed run. These cannot produce an independent scientific confirmation.
- **Exact original repository source required:** `scripts/verify_v56_native_source.py` checks the locked Git blob hashes of 12 training/runtime dependency files (including package initializer and tokenizer) BEFORE optimizer training. A local reconstruction/missing file fails the gate.
- Same V46 source AGENT model initialized identically for both arms, 200 original source AdamW training steps / 32 batch; source must qualify and retain its original test result.
- Same 512 named action triplets and 512 paid binary equivalence answers per seed, same four parity-graph pseudo-anchor sets, same 100 trainable reader values, same AdamW LR 0.012, batch 64, four factors. No true factor-state bits enter the factor optimizer. The source is frozen during factor readout training; old source skill retention is by architecture, NOT demonstrated shared-weight plasticity.
- Pretrained factor checkpoints **0,1,5,10,20,50,100**; scratch **0,1,5,10,20,50,100,200,250**. Checkpoints share one optimizer trajectory per arm/seed; they are not fresh independent trials. Scratch 250 enables a matched-total-update comparison with pretrained 200+50.
- Measure six task-law stages, five new skills right/covered/possible, full-chain gate, task-law teacher queries, CPU process time for source and factor optimization plus graph construction, feature calibration and repeated evaluation (reported as partial-pipeline time, excluding data generation); total source+factor SGD updates, graph pseudo-anchor presentations and frozen-source hashes. The engineered GF(2) learner remains a strong privileged task-class assumption.

## Interpretation

Report *correct / answered / possible* and abstentions separately, not accuracy on answered items alone. Report pretraining costs and old source-task labels alongside adaptation. Do not infer pretrained advantage merely from achieving equal or better scores at the same **new-task factor** steps, unless the *total* optimizer work (including 200 pretraining updates), CPU time and label budget also compare favorably against scratch. No optimizer-based total-cost claim if the two methods differ in hardware or source checkpoints.

At fixed 512/512 factor annotation budgets, this protocol **cannot** demonstrate decreasing new-task *label count*. A later locked label-budget study would be required, on a task family hard enough that scratch cannot already solve it cheaply. This V56 run is a diagnostic to validate the present native baseline and decide whether further representation modifications are warranted.

## Offline execution

From a full authenticated checkout of branch `research/v56-native-transfer-cost-dev`, on Windows or Linux with Python and CPU PyTorch available:

```bash
python -m unittest discover -s tests -p 'test_v56_transfer_cost_dev.py' -v
python -m unittest discover -s tests -p 'test_verify_v56_native_source.py' -v
python scripts/run_v56_offline.py --seeds 64701 64702 64703
```

The experiment refuses MKLDNN-disabled execution and records Python/PyTorch/backend settings because the prior V46 source-training phase is numerically sensitive. The runner refuses missing/modified native dependencies, writes source hashes, stdout logs, per-seed result JSON and an SHA-256 artifact manifest to `artifacts/v56_offline/`. It does not call GitHub Actions or test protected seeds.

## Validation and release decision

**Verified offline in an isolated local container:** Python 3.13.5 / PyTorch 2.10.0+cpu; 12/12 new V56 accounting/source-integrity tests passed (including deliberate missing and modified dependency gates). The current container does not contain a byte-identical private native checkout, and the integrated runner correctly failed **before optimizer use** with `MISSING_EXACT_NATIVE_DEPENDENCY`.

**Unverified:** exact native 3-seed curves, native source retention during training, entire repository tests and historical PyTorch 2.15.0 cross-runtime reproduction. These are hard blockers for a science result.

**Decision if scratch matches or exceeds pretrained total value:** Archive V56 as a negative baseline and pivot to genuinely new compositional or unknown-mechanism task families and *shared-weight* retention, rather than iterating more verification modules or declaring success on the current grammar. **Do not merge this draft based only on unit tests.**

## Offline instrumentation correction (development, not a new outcome)

After preregistration, a source-integrity/accounting review identified two omissions: package initialization (`mentra/__init__.py`) imported an unchecked tokenizer module, and the original `total_training_cpu_seconds` excluded graph construction, readout feature calibration and repeated checkpoint evaluation. The **12-source-blob** gate now covers these imports. V56 retains its original optimizer-only cost field for comparison but adds `graph_construction_cpu_seconds`, `arm_cpu_seconds_including_eval_and_calibration` and `measured_partial_pipeline_cpu_seconds`; the last is explicitly **not** total end-to-end work because data generation, requests and setup are excluded. The experimental learning protocol, input labels, seeds, optimizer, and fixed checkpoints are unchanged. Existing local tests were rerun **12/12 pass** (zero native experiments). Historical results are not reinterpreted or replaced. The current environment has CPU PyTorch 2.10.0, MKLDNN enabled but no private native checkout: source gate fails before training.
