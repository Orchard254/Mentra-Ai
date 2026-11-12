# Mentra AI — Teach. Test. Learn. Evolve.

> **Owner's long-term goal:** Build **Mentra as their own general-purpose AI model with advanced reasoning and learning**, with a maintained architecture, trained weights, training pipeline and standalone inference—not simply a teaching interface or an API wrapper. **Continual learning and reduced learning cost are research objectives for improving that model, not the entire product mission.** The five-new-skill/two-family gate is an intermediate experiment, not the finished model. See [confirmed product vision](docs/PRODUCT_VISION.md) for the two-track plan and [PROJECT_STATUS.md](PROJECT_STATUS.md) for verified progress and limitations.

**Training strategy chosen by the owner:** Mentra is trained from its own neural initialization; optionally use existing LLMs as **teachers to generate and organize independently checked training examples**, followed by targeted evaluation and remedial lessons. We are investigating whether this produces deeper reusable understanding with less data—not claiming it already works. See [adaptive curriculum strategy](docs/ADAPTIVE_CURRICULUM_STRATEGY.md).

Mentra is an original AI-model development project. The immediate work uses a small neural language-model foundation and controlled learning experiments to build toward a capable, independently executable student model. Teacher-directed lessons are optional tooling; model quality, useful capability, reliable generalization and research-backed lifelong learning are the outcomes we seek.

> **Current experimental neural core:** [Modular continual learning](CONTINUAL_RUNTIME.md) now also supports [optional causal-attention skill adapters](CAUSAL_ATTENTION_USAGE.md), introduced in merged PRs #32–#34. Causal attention improved first-skill validation learnability on two exposed development seeds, but **reuse of prior skills remains inconsistent**. Research PRs #26–#31 were archived closed/unmerged; their evidence remains on GitHub branches. [Canonical status](PROJECT_STATUS.md). **No trained student or lifelong-learning breakthrough has been promoted.**

## Current status: V0.3 official model; V0.7 research checkpoint (not promoted)

- 254,592-parameter original decoder-only Transformer with UTF-8 byte tokenization.
- V0.1: a working train/generate/checkpoint pipeline.
- V0.2: simple sentence generation on a controlled grammar (~90.7% held-out next-byte accuracy; not general English).
- **V0.3:** a local diagnostic teacher selects a weak skill, generates *verified training-only* lesson examples, supervises actual weight updates, and tests retention before selecting a checkpoint.
- V0.3 student answers `Who?` and `Action?` correctly on **12/12 and 11/12** held-out examples respectively (restricted grammar; tiny test).
- **20 historical V0.3 automated tests** were reported passing; the optional newer neural runtime has additional standalone tests (not a new model graduation gate).

**Important:** The primary demonstrated teacher is a deterministic controller, not a larger LLM. The optional chat-completions adapter can request a lesson plan from a permissioned external LLM but has not been used for a real teaching run. We have not shown advantage over a fixed-curriculum baseline.

## First free Google Colab training pilot

The [Mentra Colab notebook](notebooks/Mentra_Colab_Native_Training.ipynb) and [setup guide](docs/COLAB_START.md) train the native `MentraLM` **from a fresh random initialization** and compare fixed lessons to error-diagnosed adaptive lessons. Because this is a **private** repo, download `main` as a ZIP through GitHub and upload that archive to the notebook; **do not paste a GitHub token**. No paid GPU or external LLM API is needed. The 80-step local smoke test executed end to end but scored **0/7 on final tests in both arms**, so it establishes a training workflow—not adaptive-teaching superiority or general-purpose model capability.

## Start active model development here

**<a href="docs/DEVELOPMENT.md">Developer guide</a>** — source map, fresh setup, model preflight, test tiers, artifact restoration and current blockers.

```bash
python -m pip install -r requirements.txt
python -m mentra.devcheck --report output/developer-preflight.json
python -m pytest -q tests/test_model.py tests/test_devcheck.py
```

The preflight performs a real in-memory native `MentraLM` optimizer update and reports source hashes. It does **not** claim model intelligence, restore absent historical checkpoints or execute cloud jobs. Generated `output/` and model weights stay out of Git. The historical V0.3 weights are **not in this repository**; see [artifact handoff](ARTIFACT_HANDOFF.md) before attempting an exact historical continuation. Use [Colab instructions](docs/COLAB_START.md) for an optional free training pilot.

Historical `RESULTS_V*.md` and `BENCHMARK_V*.json` files remain in place to avoid breaking documented research. New product code should use the maintained paths from [the developer guide](docs/DEVELOPMENT.md).

## Quick start

Python 3.10+, PyTorch and pytest.

```bash
python -m pip install -r requirements.txt
python -m pytest -q

# Recreate V0.1 foundational weights.
python -m mentra.train --preset micro --steps 20 --data data/foundation.txt --output checkpoints/mentra-v0.1.pt

# Recreate the V0.2 student.
python -m mentra.experiment --preset micro --init-from checkpoints/mentra-v0.1.pt --steps 700 --batch-size 24 --lr 0.001 --eval-every 100 --windows 80 --output checkpoints/mentra-v0.2.pt --report reports/language_v0.2.json

# Train V0.3 with teacher-selected lessons, preserving earlier skills.
python -m mentra.teach --teacher local --cycles 5 --steps-per-cycle 120 --batch-size 16 --output checkpoints/mentra-v0.3.pt --report reports/qa_v0.3.json

# General text generation is still experimental / limited.
python -m mentra.generate --checkpoint checkpoints/mentra-v0.3.pt --prompt 'The farmer' --tokens 100
```

`mentra.teach` defaults to **local** deterministic teaching, with no external API requests. The generated report logs each lesson, pre/post validation accuracy, accepted/rejected checkpoints, and final held-out results.

### Optional larger-LLM lesson planner

When an approved Chat Completions-compatible teacher API is available, provide credentials through the environment; do **not** put them in source control:

```bash
export MENTRA_TEACHER_API_KEY='YOUR_API_KEY'
python -m mentra.teach --teacher chat-completions \
  --teacher-model 'YOUR_APPROVED_MODEL' \
  --teacher-endpoint 'https://YOUR_PROVIDER/v1/chat/completions'
```

This mode has unit tests with mocked requests but **no live integration test**. Remote teacher requests contain only per-skill aggregate validation accuracy, never raw evaluation examples or held-out test answers. The remote model only chooses a bounded skill; lesson examples are built locally and checked. Review provider licensing, privacy, and pricing before enabling this mode.

## Research rules

1. Celebrate incremental wins; never confuse training loss with intelligence.
2. Keep independent final tests hidden from teacher decisions and checkpoint selection.
3. Save source checkpoint, parameters, test settings and regression measurements.
4. Prefer verified synthetic targets to blindly accepting teacher outputs.
5. Compare against matched-compute baselines before claiming an efficiency advantage.
6. The teacher participates in **training only**. Exported student weights run independently.
7. Scale the model only when measured progress justifies it.

See [`RESULTS_V0.2.md`](RESULTS_V0.2.md), [`RESULTS_V0.3.md`](RESULTS_V0.3.md), and [`ROADMAP.md`](ROADMAP.md).

## V0.4a research probe: teacher-authored paraphrase lessons

Mentra V0.3 remains the current official student. An experimental V0.4a lesson attempted to teach equivalent question wordings and check retention. It succeeded on the paraphrases it explicitly taught but **did not improve accuracy on untrained question forms** (38.1% to 28.6% on a tiny 42-example diagnostic test); therefore **V0.4a was not promoted**. See `RESULTS_V0.4a.md`.

```bash
python -m mentra.paraphrase --init-from checkpoints/mentra-v0.3.pt \
  --steps 400 --batch-size 16 --eval-every 100 \
  --output checkpoints/mentra-v0.4a.pt \
  --report reports/paraphrase_v0.4a.json
```

No external teacher API or paid training service was used in this experiment. The lesson was designed manually by the assistant acting as the teacher; the trained weights were updated by ordinary local PyTorch optimization.

## V0.5 — teacher-authored copying primitive (research-only)

A 254,592-parameter V0.3 student learned to copy **89/90 previously unseen 2–4-character strings** from a nine-letter alphabet, while retaining **24/24** original QA answers on the held-out test. Earlier language validation loss fell from 0.28434 to 0.27006. However, a known robustness audit still found **0/12** on unfamiliar-name extraction and **0/12** on unfamiliar-action extraction. This is a narrow trained copying capability, **not** generalizable entity extraction. Official QA model remains V0.3.

```bash
python -m mentra.copy_curriculum --steps 800 --batch-size 20 --eval-every 200
```

See `RESULTS_V0.5.md` for the full experiment and restrictions. A high-capacity API teacher was not used; the assistant authored this focused lesson during development.

## V0.6 research: new span extraction (not promoted)

Using the V0.5 copying checkpoint, an experiment taught the student to answer `Who?` or `Action?` from one small sentence template containing never-trained short strings. On an independent final set, exact matches rose from **0/90 to 48/90**. However, syntax changes caused substantial failures, and two legacy test answers regressed across previous QA/copying skills. V0.3 remains the official student; V0.6 weights are retained for research only. See `RESULTS_V0.6.md`.

To repeat: `python -m mentra.span_curriculum --steps 600 --eval-every 150 --batch-size 20`.

## V0.7 research: structural generalization diagnostic

On never-trained sentence formats, the experimental V0.7 student scored **36/288**, compared with **5/288** for its V0.6 starting checkpoint. However, checkpoint-selection validation structures achieved only **2/192**, while unfamiliar words in familiar structures achieved **277/384**. This is a negative result for reliable structural transfer. Previous QA tests were **24/24** and copying tests **90/90** at the selected checkpoint. **The official V0.3 model remains unchanged.**

Reproduce after restoring checkpoint artifacts:

```bash
python -m mentra.syntax_curriculum --steps 1200 --eval-every 300
python -m mentra.syntax_diagnostics
```

Read [RESULTS_V0.7.md](RESULTS_V0.7.md) and [ARTIFACT_HANDOFF.md](ARTIFACT_HANDOFF.md). Binary weights and JSON experiment logs are distributed separately, not committed into Git.

## V0.8 — Compositional recombination (research, not promoted)

The component-diverse V0.8 lesson improves extraction from held-out **combinations of familiar sentence components**: 497/704 versus 236/704 for the restricted-template control in seed 808, and 508/704 versus 211/704 in seed 809. Both arms used 600 CPU optimization steps and the same source V0.7 checkpoint, with old skill regression checks. This is a controlled synthetic result, **not** general language understanding or proof of teacher-LLM superiority. The official model stays **V0.3**.

See `RESULTS_V0.8.md` and `mentra/compositional_curriculum.py`. Restore the exact V0.7 source weights using `ARTIFACT_HANDOFF.md`, then run `python -m mentra.compositional_curriculum --steps 600 --seed 808 --dataset-seed 808`. The corrected second run uses seed 809. **57 local tests passed**. Model weights and full JSON reports are in the accompanying checksummed research archive, not Git.

## V0.9 research — two-event first/last selection (not promoted)

Mentra was taught to answer four different questions about **two distinct events** in a short sentence: first actor, last actor, first action and last action. At equal training-update budgets over two seeded runs, varied surface-format teaching scored **274/768** held-out question answers versus **171/768** for one fixed format. However, the varied models answered **all four correctly on just 1/192 complete sentences**. This is **not mastery of the intended conditional rule**, and V0.3 remains the official stable model. See `RESULTS_V0.9.md` for the protocol, per-skill failure analysis and retained-capability measurements.

The V0.9 model binaries and machine reports remain outside Git in a checksum-verified archive; `ARTIFACT_HANDOFF.md` explains restoration. Reproduce with `python -m mentra.order_curriculum` after restoring required data and source checkpoints.

## V0.10 research: grouped first/last contrastive lessons (not promoted)

Two corrected CPU runs comparing ordinary single-skill training to gradual contrastive minibatches both favored contrastive teaching on fully-correct *two-event sentences*, but with only small absolute gains: **26/96 vs 22/96** (seed 1012) and **11/96 vs 8/96** (seed 1013). All four original roles must be correct for one sentence to count. **Three of four selected checkpoints scored zero complete sentences** on validation, and one ordinary checkpoint scored 1/96; the two contrastive checkpoints were selected on secondary worst-role accuracy, not complete-sentence success. The result is not yet convincing mastery. The unchanged official student remains V0.3; the V0.10 models are research-only. See `RESULTS_V0.10.md` for the exact controls, exploratory failures, retention checks and reproduction commands. Source checkpoints and V0.10 weights require the external artifact archive.


## Efficient experiment orchestration

A lightweight CLI wraps the existing teacher-authored experiments without changing their training algorithms. It logs wall-clock run time and checkpoint provenance, refuses to overwrite earlier outputs, and creates checksummed **incremental artifact archives** rather than re-uploading the entire model lineage.

```bash
python -m mentra.workflow inventory
python -m pytest -q tests/test_workflow.py
python -m mentra.workflow --help
```

See [WORKFLOW.md](WORKFLOW.md) for recorded-run, artifact-bundling and recovery commands. The `V0.10` historical full-lineage archive is our verified cold backup; source and validation remain under version control. The workflow CLI does not automatically train, merge, upload or promote model weights.

## V0.11b: frozen new-format audit (no training)

Four V0.10 models were evaluated on newly frozen, family-balanced sentence structures and independent synthetic words. **All four scored 0/192 all-four-correct sentences on their fresh final splits**, despite nonzero individual role scores; validation performance was concentrated in one connective format. This is evidence of structural brittleness, **not** a new release. The V0.3 official checkpoint remains unchanged. See `RESULTS_V0.11b.md` and `BENCHMARK_V0.11b_PROTOCOL.json`.

## V0.12 — Fresh synthetic structural-diversity experiment (research only)

Two CPU experiments compared identical semantic two-event questions rendered in either one fixed or eight varied training formats. With fresh five-letter words and four independent held-out final sentence families, **only seed 1212 showed a small complete-sentence gain: 5/128 diverse versus 0/128 restricted**. Seed 1213 scored 0/128 in both selected arms; its highest-scoring diverse candidate failed old-skill retention. The experiment is **not a model promotion**, and V0.3 remains official. See `RESULTS_V0.12.md` and the frozen `BENCHMARK_V0.12_PROTOCOL.json`. Full machine reports and qualifying weights are preserved as a small incremental backup, not committed to Git.

## V0.13: Balanced rehearsal scheduler and retention audit (no new release)

A code-level audit discovered that the old replay-step indexing starved original `Who?`, earlier grammar `Who?`, and first-position order skills during V0.10/V0.12 training. The corrected scheduler covers all skills, and an equal-update, two-seed diagnostic prevented the old `Who?` regression in both runs. **However**, per-role checks show significant remaining first-actor forgetting despite passing the old aggregate gate; no weights were promoted. See `RESULTS_V0.13.md`, `mentra/rehearsal_policy.py` and `mentra/rehearsal_study.py`. Historical V0.12 training defaults to its original `legacy` schedule for reproducibility. New experiments should explicitly choose the `balanced` schedule **and use per-role retention gates**.

## V0.14 — Strict role retention and new structural splits (pilot stopped; no promotion)

The V0.13 repaired rehearsal coverage was compared to an **opt-in first-actor-heavy replay schedule** on disjoint five-letter synthetic data and new sentence-format families. The V0.14 protocol was frozen in GitHub before training. An equal-budget 40-update diagnostic pilot found **0/72 complete validation sentences** for both methods. Both lost too much of the older grammar-action skill (21.88/28.12 percentage points versus a 20-point individual-role limit). **No checkpoint qualified and the planned 240-update replications were cancelled; no fresh final test was evaluated.** The stable V0.3 model and all earlier weights remain untouched.

See `RESULTS_V0.14.md` for the exact measurement and `BENCHMARK_V0.14_PROTOCOL.json` for the frozen specification. New module: `mentra.retention_transfer_v014` (research-only). This code adds a strict per-role checkpoint gate while retaining V0.12's legacy default for historical reproducibility. No additional Library backup was necessary.

## V0.15 — Training-gradient interference diagnosis (no training)

Using preserved V0.10 research checkpoints and **training-only** V0.14 examples, the audit found negative new-versus-old gradient dot products for the previous grammar-action skill in **8/12** and **11/12** sampled pairs across two starting checkpoints. Other roles showed substantial checkpoint dependence. An initial virtual SGD step was too large for local inference; a separately frozen **post-hoc** clipped-step calibration matched the first-order direction on all **48 fitted-batch probes**, but transfer to different training minibatches was unreliable. This is **not** causal proof of earlier forgetting. No model was trained or promoted. See `RESULTS_V0.15.md`, `mentra/gradient_interference_v015.py`, and `mentra/gradient_step_calibration_v015.py`. All **126 collected tests passed across five smaller runs**. V0.3 remains official; no new artifact archive is necessary.

## V0.16 — Matched-minibatch optimization diagnostic (no model release)

Using the same 40 training minibatches and original V0.10 research weights, blocked rehearsal, spaced rehearsal and tighter gradient clipping each scored **0/72 complete sentences** on already exposed V0.14 pilot validation. All three met old-skill regression limits, but **none improved the new skill**. This is a bounded, post-hoc CPU calibration rather than an independent generalization result. No new model weights were saved; official V0.3 remains unchanged. See `RESULTS_V0.16.md` and `mentra/optimization_pilot_v016.py`.

## V0.17: tiny four-role learnability check (research-only)

The unchanged V0.10 research model fitted 16 answer-supervised questions across four fixed two-event sentences in 20 CPU steps and held **4/4 complete sentences** at step 40. **In-sample memorization only**: no unseen formats or independent final-test cases, no prior-skill retention and no checkpoint promotion. The baseline was 0/4 complete sentences. This rules out an absolute inability to fit this *tiny* fixed task, not the known generalization and forgetting bottlenecks. See `RESULTS_V0.17.md` and `BENCHMARK_V0.17_LEARNABILITY_PROTOCOL.json`.

## V0.18 — Familiar-word recombination succeeds, syntax transfer fails (research only)

After repeating V0.17's 40-update in-sample training, Mentra answered **7/8 complete sentences (31/32 questions)** on new actor/action *combinations* formed from training words in the original fixed format; the source checkpoint scored 0/8 complete sentences. On two new punctuation/sentence formats, it scored **0/8** when the semantic pairs were trained and **0/16** when both combinations and formats were new. This is a small synthetic, one-run **one-time heldout probe**, not general-language mastery or a retained release. The original official V0.3 remains unchanged; no model weights were saved. See `RESULTS_V0.18.md` and `BENCHMARK_V0.18_PROTOCOL.json`.

## V0.19: fixed-versus-varied syntax transfer (research; not promoted)

A frozen, matched-semantic 120-update CPU experiment compared training on one known sentence format against four formats, across two optimization seeds. On fresh validation sentence structures, the varied arm scored **2/24 complete four-answer sentences** in one seed (versus **0/24** for the fixed arm), but **every trained checkpoint failed strict earlier-skill retention**. No checkpoint qualified, so the independent final test remains unexamined. V0.3 remains the official model. See `RESULTS_V0.19.md`, `BENCHMARK_V0.19_PROTOCOL.json` and `benchmarks/v0.19_matched_structure_transfer.json`. Research lesson: improving new-format accuracy without protecting prior roles is not acceptable progress.

## V0.20: Learning rate and old-skill retention (research only)

With identical minibatches and 80 CPU updates, lowering AdamW learning rate from 0.00035 to 0.00010 improved **in-sample** four-answer accuracy from **0/16 to 13/16** (seed 2020) and **4/16 to 13/16** (seed 2021). The reduced-rate run passed the strict previous-role retention checks in both seeds, whereas the original-rate run failed both. **No independent structural transfer has been established; no model was promoted.** See [RESULTS_V0.20.md](RESULTS_V0.20.md), the frozen protocol, and `mentra/learning_rate_v020.py`. V0.3 remains the official stable model.

## V0.21: reduced-rate structural transfer is format-specific (research only)

Two seeded, matched 120-update experiments compared AdamW rates `0.00035` and `0.00010` on the same known-word task, with two **fresh** held-out composed punctuation formats and per-role historical retention. Reduced-rate training reached **8/8 fully correct unseen-combination sentences in the first new format**, at retention-safe steps in one or both seeds, but **0/8 in the second new format in every arm**. The original rate never answered a complete new-format sentence and failed old-skill retention at every check. Because the frozen selection required success across **both** formats, no candidate qualified; the independent final remained sealed and no weights were promoted. See `RESULTS_V0.21.md`, frozen `BENCHMARK_V0.21_PROTOCOL.json` and `mentra/structural_rate_v021.py`. Official model V0.3 unchanged.

## V0.22: The format failure is concentrated in actor/action separators (research only)

V0.22 reproduced both reduced-learning-rate V0.21 training seeds and compared eight post-hoc input-format ablations using **only the original trained semantic pairs**. Changing `:` to `/` between actors and actions reduced full four-answer accuracy by an average of **2.25/4 sentences**; adding `A:`/`B:` labels by 1.50/4, whereas changing the event joiner had little effect (+0.25/4). More importantly, the **slash-format V0.19 training control itself scored just 0/4 and 1/4** across seeds. Thus inconsistent *learning of trained formats* is a priority, not merely transfer to new formats. This is post-hoc descriptive evidence and **not** independently verified generalization. The independent final stays sealed, V0.3 official unchanged. Read [RESULTS_V0.22.md](RESULTS_V0.22.md) and its original and repaired frozen protocols.

## V0.23–V0.24b — Low-cost position and prefix-symbol research (no release)

V0.23's two-seed CPU position-jitter experiment was independently rerun with **all non-timing machine fields reproduced exactly**. V0.24b then compared spaces-only training with matched-length spaces-or-underscores training, for three optimizer seeds and 80 steps per arm. The mixed policy improved complete four-answer accuracy on a +5-space shift (**7/12 versus 2/12**) but regressed on the base format (**10/12 versus 12/12**); unseen-symbol gains were concentrated in one seed. Neither study passed the complete prior-skill retention gate, and **neither establishes generalizable role understanding**. No checkpoints were saved or promoted: V0.3 remains official. See `RESULTS_V0.23.md`, `RESULTS_V0.24b.md`, `BENCHMARK_V0.24b_PREFIX_SURFACE_PROTOCOL.json` and the reproducible CPU script `mentra/prefix_surface_v024.py`. The aborted initial V0.24 protocol is preserved in Git history; V0.24b was repaired and re-frozen **before any training**.

## V0.25 — Sentence semantics factor interaction (research; no promotion)

A two-seed, matched-exposure CPU study compared **paired** versus **shuffled** teaching of agent, patient, action and negation, using synthetic active/passive sentences. On held-out actor–patient–verb combinations the paired approach did not consistently beat shuffled teaching. The most striking failure was **0/48 correct negation answers** for the *untrained passive-negative construction* in both arms, despite 45/48 (shuffled) and 46/48 (paired) polarity correctness on active negatives. Both arms also underfit trained sentence forms and failed a historical order-skill sentinel. Results reproduced exactly on a second run, but remain exploratory: we cannot distinguish an unseen local phrase (`was not`) from deeper failure of semantic composition. No checkpoint was saved; official V0.3 unchanged. See [RESULTS_V0.25.md](RESULTS_V0.25.md), [BENCHMARK_V0.25_SEMANTIC_FACTORS_PROTOCOL.json](BENCHMARK_V0.25_SEMANTIC_FACTORS_PROTOCOL.json) and [mentra/semantic_factors_v025.py](mentra/semantic_factors_v025.py).

## V0.26 — Missing phrase exposure versus semantic composition (research only)

The frozen two-seed lexical-bridge diagnostic compared 24 matched auxiliary negation minibatches using `X did not V.` versus `X was not V.`, while neither arm trained on the target `Y was not V by X.` construction. With the same source model, 96 identical core-task minibatches, 40 identical replay batches and 160 CPU updates per arm, held-out passive-negative `Negated?` improved from **0/48 to 46/48** with the `was not` bridge. However, complete four-answer success was only **1/48**, and positive-passive polarity regressed **48/48 to 33/48**. Historical `last_action` retention also failed on a tiny sentinel. This is evidence that local phrase coverage matters; it is **not proof of abstract compositional understanding or safe continual learning**. Both runs reproduced exactly (excluding timing); no checkpoint was saved/promoted. See [RESULTS_V0.26.md](RESULTS_V0.26.md) and [mentra/lexical_bridge_v026.py](mentra/lexical_bridge_v026.py).

## V0.27 — Sentence-level relationship records (research; no release)

A frozen, two-seed CPU experiment compared direct four-question training with learning a compact `agent|patient|action|negated` record from the same synthetic sentences. On held-out event combinations, **direct QA achieved 29/160 all-four-correct**, while the record objective achieved **0/160** and generated only **35/160 syntactically valid records**. Both approaches failed all complete tests with unfamiliar names. The result was independently reproduced exactly (except elapsed runtime); four preregistered integrity tests passed. Record supervision had **2.65× more output-target bytes** and a harder output task, so this does not establish direct QA as universally better. The seven-question catalogue (including a `not stated` answer) is generated by the oracle, **not by the student**. Neither arm passed a full old-skill retention gate; no weights saved or promoted. See [RESULTS_V0.27.md](RESULTS_V0.27.md), [BENCHMARK_V0.27_RELATIONAL_RECORD_PROTOCOL.json](BENCHMARK_V0.27_RELATIONAL_RECORD_PROTOCOL.json) and [mentra/relational_records_v027.py](mentra/relational_records_v027.py).

## V0.28b — Single-pattern mastery gate (not mastered, no promotion)

Frozen CPU-only lesson: extract the agent in a short *active* synthetic sentence (agent happens to be the first word). At just **80 updates**, both optimizer seeds improved from **0/40 training, 0/24 unseen-combination validation** to **40/40 and 24/24**; scores stayed perfect through 240 updates. Crucially, **earlier action-extraction roles regressed** beyond the predeclared retention limit in both seeds, so the stage **failed mastery** and the independent final was **not opened**. Copying stayed 12/12 on a small sentinel. Corrected V0.28b was frozen after a pre-result retention-scorer type bug in V0.28. Read [RESULTS_V0.28b.md](RESULTS_V0.28b.md), the [frozen V0.28b protocol](BENCHMARK_V0.28b_AGENT_MASTERY_PROTOCOL.json), and the [source](mentra/mastery_stage_v028.py). No weights saved/released; official V0.3 unchanged.

## V0.29 — Balanced rehearsal follow-up (not mastered)

V0.28b's one-pattern agent lesson achieved **40/40 training and 24/24 unseen-combination validation** in both optimizer seeds by step 80 but regressed older action extraction. V0.29 tested **50%** old-skill replay instead of **25%** at the same 240-step CPU budget; both seeds again reached 40/40 and 24/24 by step 160, **but neither passed older-skill retention**. In seed 2802, historical first-action accuracy dropped from 6/8 to 1/8. The independent final remains unopened, official V0.3 unchanged, and no weights were saved. This is a narrow fixed-syntax task; neither protocol proves generalized actor understanding. Next focus: role-specific forgetting and targeted rehearsal, not more new patterns. See [RESULTS_V0.28b.md](RESULTS_V0.28b.md), [RESULTS_V0.29.md](RESULTS_V0.29.md), and [V0.29 protocol](BENCHMARK_V0.29_BALANCED_REPLAY_PROTOCOL.json).

## V0.30 — Historical replay coverage diagnosis (no promotion)

A code audit found that old order-task replay sampled only the **first 12 of 840 examples per role** (1.43% of that role's training pool). V0.30 preregistered a same-budget, matched-role-schedule comparison of this sampler against sampling across the full 840-example pool; the narrow control reproduced V0.28b **exactly** at all measured checkpoints. Widening rehearsal improved historical *last action* in one seed but not consistently across both: agent validation stayed **24/24** in both seeds, yet **all historical retention gates failed**. On a 32-case/role expanded diagnostic, the untouched source was already **26/32 first actor, 0/32 last actor, 17/32 first action and 17/32 last action**. We must distinguish previously mastered skills from weak historical task scores before using a cumulative mastery curriculum. No independent final scored, no weights saved, official V0.3 unchanged. See [RESULTS_V0.30.md](RESULTS_V0.30.md), [frozen protocol](BENCHMARK_V0.30_REPLAY_COVERAGE_PROTOCOL.json), and [source](mentra/replay_coverage_v030.py).

## V0.31 — Pattern evidence rather than lesson labels

We now distinguish **patterns** (candidate reusable regularities in sentences) from **skills** (measured tasks that may rely on those patterns). A read-only, hash-checked CPU inventory scored the archived **official V0.3** and **research V0.10** separately. Both reached **12/12** for familiar Who?/Action? questions, but performance degraded under leading-prefix shifts: V0.3 Who? **7/12 Now**, **6/12 At dawn**; V0.10 Who? **1/12**, **7/12**. V0.10 copied **24/24** short historical validation strings versus V0.3 **0/24**; this does **not** transfer the research skill into the official checkpoint. No assessed pattern qualifies as broadly mastered. Both audit runs reproduced exactly and three integrity tests passed; no training or sealed test accessed. See [PATTERN_LEDGER.md](PATTERN_LEDGER.md), [the frozen protocol](BENCHMARK_V0.31_PATTERN_INVENTORY_PROTOCOL.json) and [the raw read-only metrics](benchmarks/v0.31_pattern_inventory.json). The next **proposed**, unrun lesson starts from official V0.3 and targets one actor-invariance pattern while protecting its previously demonstrated Action? skill.
