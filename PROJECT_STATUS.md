# Mentra — project status and product direction
**As of 2026-11-12 · Evidence audit; not a model-release announcement**

## Product mission

**Owner-confirmed long-term product goal:** Build and own **Mentra, an independent general-purpose AI model with advanced learning and reasoning capabilities**—with its own maintained architecture, trained weights/checkpoints, tokenizer, data/training pipeline, evaluations, and standalone inference/deployment path. It should grow beyond restricted experimental grammars toward useful language understanding, reasoning and generalization. Mentra must not be merely an API wrapper, a scripted teacher, or a retrieval/FAQ product. Standard ML techniques and tools can be used; the actual student model and its capabilities must be independently demonstrable.

**Distinctive research goal:** Make that owned model improve through accumulated learning: acquire new skills without rehearsing old labeled training examples, retain previously qualified abilities, reuse learned representations when beneficial, generalize to unfamiliar relationships, and reduce *total* marginal learning costs (labels, compute, time and memory) relative to strong controls. The five-new-skill/two-family evaluation is a **scientific intermediate gate**, not the terminal definition of the product. Teaching is only one possible training strategy, not the mission.

**Product-and-research plan:** [Confirmed Mentra product vision](docs/PRODUCT_VISION.md). Build and independently evaluate useful conversation, writing, coding, analysis, reasoning and instruction-following capabilities **alongside** lifelong-learning research. A five-skill transfer benchmark alone does not make a general-purpose AI model. The historical narrow V0.3 checkpoint is not a general-purpose model release.

## Current honest verdict

**Research system with a working small-model training pipeline; NOT a finished general-learning product and NO demonstrated lifelong-learning breakthrough.**

The default branch `main` still calls the narrow V0.3 checkpoint the official stable student. Research results and new scripts exist across draft branches; the official checkpoint binaries are not included in GitHub. V0.45 and V0.46-a2 reports are in `main`; newer V47–V57 research remains unmerged. GitHub Actions cannot currently execute because the account has exhausted its credits. Offline execution is acceptable if authentic source hashes, tests, and artifacts are verified.

### What the experiments established

| Group | What was attempted | Best supported result | What was NOT established |
|---|---|---|---|
| V0.1–V0.3 | Train/generate/checkpoint small original Transformer; narrow QA teacher | Trainable model and basic controlled grammar QA. Official V0.3 reports 12/12 Who and 11/12 Action on tiny heldout samples | General language comprehension, reliable open-world answering, lifelong learning |
| V0.4–V0.36 | Copying, paraphrases, unseen syntax, agent/patient/role binding, replay and retention probes | Narrow copying and some familiar-component recombination; numerous useful falsifications | Robust novel syntax/compositional transfer, no-forgetting |
| V0.39–V0.46-a2 (main) | Repeated/constant/periodic rule pretraining and strict transfer evaluation | V0.45 CONFIRMED slower acquisition for both pretrained arms on 10/10 paired seeds. V0.46-a2 reported very fast new-task acquisition on 6 **completed** mixed-pretrain runs but overall **INCONCLUSIVE_PRETRAIN**, with enormous prior pretraining budget and 4/10 incomplete. | Reproducible decrease in total sample/compute cost; rule comprehension across families |
| V46–V47 (draft PR #26) | Hidden-factor access, action-localized readers, signed verifier graph | Dev diagnostics showed factor information readable at token states and a reconstructed repaired reader could recover all factor bits; equally strong scratch repaired reader also succeeded | Pretrained advantage, authentic 3-seed full native confirmation for V47, shared-weight continual learning |
| V48–V52 (draft PR #26) | Fixed-grammar symbolic parser, multi-stage rule solver, corrupted verifier repair | Synthetic/symbolic graph reasoning and one-error repair in narrow specified models | Unknown-mechanism rule discovery or a neural lifelong learner |
| V53–V55 (draft PRs #27–#29) | Reduced verifier queries, distinct graph cross-links, fallback | Reconstructed development cost improved (V52 1,128 versus V53/V54 626 verifier answers across six seed/codebook calibrations). Two-error graph consistency failures were found; V55's repair works under limited fresh-corroboration assumptions | Real-world correlated-noise robustness, lower **total skill-learning** cost |
| V56 (draft PR #30) | Matched native pretrained/scratch learning curves, complete cost and equivalent old+new skill portfolios | Measurement, provenance and offline unit tests; no native run completed because full exact private checkout unavailable in local runtime | Any actual V56 learning-curve outcome or pretrained total-cost advantage |
| V57 (draft PR #31) | **Real PyTorch**, separate small synthetic model, shared-parameter sequential learning without rehearsal versus EWC/frozen/projection/independent networks | Across 3 development seeds every tested shared or frozen method failed full 6-task retention; six separately stored models retained mastery. Replayed test and benchmark results matched | Native Mentra Transformer success, novel semantics, declining per-skill resources |

**Interpretation:** The independent-model baseline has made retention feasible *by isolating weights*, but that is not yet proof of transfer/reuse or memory efficiency. Frozen feature reuse alone did not solve the tested XOR tasks. The strongest repaired symbolic reader allows scratch to match pretraining, meaning it cannot demonstrate useful transfer.

### Scorecard for the original five claims

| Goal | Verified status |
|---|---|
| Working original model training/inference tools | **YES, narrow and experimental** |
| Learn new rules rather than memorize familiar surface forms | **PARTIAL, only engineered/synthetic families** |
| Preserve five new skills while genuinely updating shared learned knowledge, with no old-data rehearsal | **NO** |
| Previous learning reduces cost of later skills versus a fair equal-capability scratch portfolio | **NO** |
| Generalize to unfamiliar mechanisms and independently confirm success | **NO** |

## Engineering state

- **Active coding workspace prepared (PR #37 merged):** [Developer guide](docs/DEVELOPMENT.md) identifies maintained native model, training, inference, continual learning, tests, Colab and immutable research evidence. `python -m mentra.devcheck` provides an offline, cross-platform source/runtime check plus one in-memory native neural gradient update; **7/7 focused local tests passed** against the exact original model/tokenizer code. `.gitignore` now excludes Colab outputs, local credentials and model artifacts; pytest discovery and a PR checklist are in place. **The complete repository test suite and hosted CI were not verified by this preparation PR.** The historical V0.3 binary remains outside GitHub and needs separately hash-verified restoration for exact reproduction.
- **Production-core integration:** Merged PRs #32 (modular neural skill runtime), #33 (trainable vocabulary readout), #34 (optional causal-attention skill adapters), and **#35 (opt-in cross-skill raw-source provenance checks)** on the original native `MentraLM`. None is an official model release or independently confirmed lifelong-learning success. The strict mode uses declared `source_text` and stored hashes to reject repeated raw sentences across training sessions, even when the questions differ; absence of a previous source-hash inventory cannot be certified retrospectively.
- **Native actor-skill learnability improved, but transfer remains unsolved:** merged PR #34 adds optional, strictly causal per-skill attention with schema-v3 checkpoint support; v1/v2 behavior preserved. On **two previously inspected development seeds**, a 14,336-parameter causal adapter qualified the actor skill at 300 training steps (67/72 and 71/72 validation), whereas the exactly parameter-matched plain adapter did not qualify by 700 steps (51/72 and 57/72). In actor→recipient learning, reuse succeeded on seed 723 but failed seed 722; no-reuse qualified both. Prior actor weights/logits were identical after recipient learning. This is **not** independent fresh-seed proof, strict no-old-input rehearsal, lower total cost over five skills, or shared-weight plasticity. Official V0.3 weights still unavailable in GitHub.

- `main`: stable historical evidence, not an integrated final release; no product service or independently verified downloadable latest student checkpoint.
- **Research PRs #26–#31 archived CLOSED, unmerged (2026-11-12).** Their source branches, commits, comments, and negative-result evidence remain available. PR #26 has 538 changed files and is not suitable for bulk integration. #27–#29 are unpromoted verifier experiments; #30 lacks exact native execution; #31 is a negative synthetic neural control. **No open PRs remain from that stack.**
- V47 source-derived mirror and V57 small PyTorch experiment are not equivalent to an exact native Mentra Transformer confirmation. Protected V46 seeds `64801–64805` remain unused in later research.

## New development evidence: strict-input transfer protocol (2026-11-12)

On only two **previously exposed** development seeds, native actor/recipient training used **disjoint underlying raw sentences**, not just different question/answer labels. With the same old+new model portfolios and source pretraining restricted to old training sentences:

- Seed **722**: actor qualified at **400** optimizer updates; recipient **without reuse failed** after 700 (53/72 validation), while **existing positive gated reuse qualified** at 450 (72/72).
- Seed **723**: actor qualified at **350**; recipient no-reuse qualified at **400** (67/72), while reuse qualified at **300** (69/72).

This is a promising development signal, **not** a proof of steadily decreasing skill acquisition cost, independently replicated transfer, unseen-mechanism language understanding or successful lifelong learning. Actor 400→recipient 450 does not reduce marginal updates in seed 722. No heldout final test was opened. The experimental signed-gate option did not outperform the existing positive reuse consistently and was **not merged**. See [strict-disjoint source and raw development curves](docs/research/STRICT_DISJOINT_REUSE_DEVELOPMENT_2026-11-12.md). Local original-native suite: **38/38 tests PASS**; GitHub-hosted Actions not claimed as run.

## Product-first decisions (no more version inflation)

**Gate 1 — One authentic executable native core.** Assemble/verify full repository source and checkpoint provenance, run one affordable offline native baseline and strong scratch comparison. Obtain runnable weights and a deterministic inference entrypoint. CI credits are not a scientific prerequisite. Do not fabricate missing weights or silently substitute reconstructed mirrors.

**Gate 2 — Retention and real representation reuse.** Develop a modular *neural* learner with shared reusable representations, selective plasticity and bounded additional adapters/parameters. New-task labels must update a learned component; old labeled examples are not replayed. Compare independently stored networks, frozen shared core, naïve joint plasticity, and regularization with matched old+new skill portfolios and measured memory. Avoid exposing hidden true factor states, supplied task-law coefficients, or special-case symbolic solvers to the learner.

**Gate 3 — Demonstrate decreasing marginal acquisition costs.** Five successive skills in at least two families; stop training at prespecified validation mastery thresholds; charge **actual labels, compute, wall/CPU time, stored weights and all auxiliary supervision** per skill. Require each new skill to benefit from prior learning and earlier skills to remain qualified. Scratch/independent baselines must be competitive.

**Gate 4 — Independent confirmation.** Freeze the full code/protocol before using an independent confirmation suite with unfamiliar syntax/content/mechanisms and untouched seeds, prove no data/teacher/test leakage, publish raw traces and failed runs.

**Gate 5 — Deliver a runnable student.** Produce versioned model weights, documented local install/inference, benchmark card and integration tests. Package only a capability supported by actual results; do not replace the scientific learner with a retrieval/FAQ interface or pretend it is a finished autonomous AI.

**Immediate stop/go rule:** Do not spend further effort on V53–V55 graph-only variants unless they block actual neural learning. Keep the closed PR #26–#31 branches as archival evidence; extract only individually verified components through small PRs. Do not promote new weights or use protected seeds until native first-skill qualification, retention and matched transfer gates pass. No invented time-to-breakthrough.

This document summarizes existing reports; it does not alter archived protocols or adjudications. Evidence originates in the repository's `docs/`, `benchmarks/`, `README.md`, closed research PRs #26–#31 and merged core PRs #32–#33.
