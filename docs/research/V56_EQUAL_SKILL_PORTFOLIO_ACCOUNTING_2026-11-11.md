# Mentra V56 — equal-skill portfolio comparator (development-only)

## Why the original comparison is incomplete

V56 contrasts a model pretrained on the old AGENT skill and adapted to five additional rule tasks with a scratch factor reader that has **never been required to learn AGENT**. Raw scratch-factor updates alone cannot be used as a fair **old-plus-new lifelong-learning portfolio** comparator. At the same time, ignoring the 200 AGENT source updates in the pretrained arm would conceal total cost.

V56's original native training and checkpoint protocol remain unchanged. This addition is **post-processing only**.

## Three explicitly distinct baselines

1. **Pretrained old+new portfolio:** original AGENT-trained native base plus a learned factor head. Cost: 200 AGENT updates + F factor updates. Original AGENT old-task retention is verified in V56, but native base is frozen during factor training.
2. **Scratch factor-only:** fresh native initialized for new factor acquisition, without a mastered AGENT skill. Cost: F updates. Valid as an incremental new-only baseline, **not** an equal-skill portfolio.
3. **Scratch old+new portfolio:** retain a separately trained AGENT model while learning the new factor reader from scratch. Cost: 200 AGENT updates + F factor updates. Old-task retention is structural isolation; it is not shared-weight plasticity.

Both equal-skill portfolios pay 256 original AGENT training examples and 96 validation labels, plus the current new-task annotations: 512 labeled action triplets, 512 verifier bits, and downstream task-law labels. The scratch portfolio likely uses an extra native model in deployment, but parameter-memory bytes are **not yet measured**, so this is not a measured memory advantage for pretrained.

## Postprocessor and gates

`scripts/analyze_v56_skill_portfolio_dev.py` reads raw V56 native JSON without modifying the model. It refuses unqualified or mutated old source, unregistered/protected seeds, missing source CPU, hidden pretraining cost, differing oracle supervision budgets, old-label rehearsal, impossible task totals, missing checkpoints, and repeated/out-of-order optimizer checkpoints. It reports exploratory **earliest development-test checkpoint** full-chain mastery for each arm. Those tests are repeatedly viewed; these are not sealed prospective checkpoint selections and are not claims of fresh-seed generalization.

For CPU, pretrained's partial-pipeline result already includes original source training. The scratch old+new portfolio adds the **same measured source-training CPU time** to its factor-only partial pipeline result. These still exclude data generation, some setup and full end-to-end latency.

The existing offline runner `scripts/run_v56_offline.py` automatically calls the analyzer after native V56 benchmark completion, then includes `equal_skill_portfolio.json` and its trace in the artifact manifest.

## Actual validation

- Isolated local environment Python 3.13.5 / Torch 2.10.0+cpu.
- **23/23** offline logic/unit tests pass across original V56 cost/source-provenance tests and **11/11 new equal-portfolio tests**.
- The analyzer, tests, and offline runner patch were read back from GitHub and matched locally tested Git blob hashes.
- The exact native runner was invoked but **failed before optimizer training** on `MISSING_EXACT_NATIVE_DEPENDENCY: mentra/__init__.py`; this environment cannot clone the private GitHub checkout directly.
- **No actual V56 model checkpoints, neural performance comparisons, CPU portfolio timings or memory measurements are available**. Development seeds 64701–64703 only, protected 64801–64805 untouched. GitHub Actions out of credit and unused.

## Promotion decision

Keep V56 a draft, unmerged diagnostic. Do not select a winner based on an example unit-test fixture. Only after exact-source native curves exist, apply equal-skill portfolio accounting and check old skill retention, downstream mastery, human/teacher label counts, optimizer steps, CPU, parameter memory, and validation-selected checkpoints. Any claim of shared-weight zero-rehearsal continual learning additionally requires **actual shared neural weight updates**, not frozen-path routing.
