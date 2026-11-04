# Mentra AI — Teach. Test. Learn. Evolve.

Mentra is an original, incremental teacher–student language-model research project. The objective is to test whether targeted lessons and verified progress can help small models acquire capabilities efficiently.

## Current status: V0.3 official model; research experiments through V0.7

- 254,592-parameter original decoder-only Transformer with UTF-8 byte tokenization.
- V0.1: working train/generate/checkpoint pipeline.
- V0.2: simple sentence generation on a controlled grammar (~90.7% held-out next-byte accuracy; not general English).
- **V0.3:** a local diagnostic teacher selects a weak skill, supplies verified training-only examples, supervises weight updates, and checks retention before selecting a checkpoint.
- V0.3 student answers `Who?` and `Action?` correctly on **12/12 and 11/12** held-out examples respectively (restricted grammar; tiny test).
- **50 automated tests** pass in the local V0.7 research workspace.

**Important:** The demonstrated teacher is deterministic, not a larger LLM. An optional Chat Completions adapter can request a lesson plan from a permissioned external LLM but has not been used for a real teaching run. We have not shown advantage over a fixed-curriculum baseline.

## Quick start

Python 3.10+, PyTorch and pytest.

```bash
python -m pip install -r requirements.txt
python -m pytest -q

# Recreate V0.1 foundational weights.
python -m mentra.train --preset micro --steps 20 --data data/foundation.txt --output checkpoints/mentra-v0.1.pt

# Recreate V0.2.
python -m mentra.experiment --preset micro --init-from checkpoints/mentra-v0.1.pt --steps 700 --batch-size 24 --lr 0.001 --eval-every 100 --windows 80 --output checkpoints/mentra-v0.2.pt --report reports/language_v0.2.json

# Train V0.3 with teacher-selected lessons, preserving earlier skills.
python -m mentra.teach --teacher local --cycles 5 --steps-per-cycle 120 --batch-size 16 --output checkpoints/mentra-v0.3.pt --report reports/qa_v0.3.json

# General text generation is still experimental / limited.
python -m mentra.generate --checkpoint checkpoints/mentra-v0.3.pt --prompt 'The farmer' --tokens 100
```

The V0.3 report logs lessons, validation accuracy, accepted/rejected checkpoints, independent final results, and language retention.

### Optional larger-LLM lesson planner

With an approved Chat Completions-compatible teacher API, provide credentials through the environment; never commit them:

```bash
export MENTRA_TEACHER_API_KEY='YOUR_API_KEY'
python -m mentra.teach --teacher chat-completions \
  --teacher-model 'YOUR_APPROVED_MODEL' \
  --teacher-endpoint 'https://YOUR_PROVIDER/v1/chat/completions'
```

This mode has mocked unit tests but **no live integration test**. It sends only aggregate skill validation metrics, never raw evaluation prompts or final test answers. The LLM chooses a bounded skill; training examples are locally generated and verified. Review provider terms, privacy and budget before enabling it.

## Research rules

1. Celebrate incremental wins; never confuse training loss with intelligence.
2. Keep final tests hidden from teacher decisions and checkpoint selection.
3. Save source checkpoints, parameters, test settings and regression measurements.
4. Prefer verified synthetic targets to blindly accepting teacher outputs.
5. Compare against matched-compute baselines before claiming efficiency advantages.
6. The teacher participates in **training only**. Exported student weights run independently.
7. Scale only when evidence justifies it.

See `RESULTS_V0.2.md`, `RESULTS_V0.3.md` and `ROADMAP.md`.


## V0.5 — Teacher-authored copying primitive (research only)

An original 254,592-parameter V0.3 student learned to copy **89/90 previously unseen strings of 2–4 letters** drawn from a nine-letter alphabet while retaining **24/24** old QA answers on the held-out test. Language validation loss improved from 0.28434 to 0.27006. Crucially, the student still scored **0/12** on unfamiliar actor extraction and **0/12** on unfamiliar action extraction. It is **not** a general entity-extraction capability. Official model remains V0.3.

Run the teacher-authored experiment with `python -m mentra.copy_curriculum --steps 800 --batch-size 20 --eval-every 200`. Read RESULTS_V0.5.md for setup, limitations and full numbers. No paid teacher API was called.

## V0.6 research: unfamiliar span extraction (not promoted)

Starting from V0.5 copy-specialist weights, a controlled experiment trained Mentra to answer Who? or Action? from one fixed short-sentence template. On a fresh held-out set of synthetic actor/action words, exact matches improved from **0/90 to 48/90**. Syntax changes led to major failures and two old test answers regressed. **V0.3 remains the official student**; V0.6 weights are research only. See RESULTS_V0.6.md.

Reproduce: `python -m mentra.span_curriculum --steps 600 --eval-every 150 --batch-size 20`.


## V0.7 research: syntax transfer (not promoted)

A 254,592-parameter student continued from V0.6 achieved **36/288** correct answers on three never-trained final sentence structures, compared with **5/288** for V0.6. However, on two different withheld validation structures it achieved only **2/192**; with unfamiliar words in trained structures it achieved **277/384**. The results demonstrate a serious dependence on known sentence structure. Old QA and copying final checks were **24/24** and **90/90**, respectively. V0.3 remains the official model.

To reproduce after restoring artifacts from ARTIFACT_HANDOFF.md:

~~~bash
python -m mentra.syntax_curriculum --steps 1200 --eval-every 300
python -m mentra.syntax_diagnostics
~~~

Read RESULTS_V0.7.md for the full protocol and honest limitations. The experimental V0.7 checkpoint and JSON reports remain outside Git and are supplied in the archived research handoff.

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

## V0.11b: frozen fresh-format audit (no training)

Four saved V0.10 checkpoints were evaluated against newly frozen, balanced sentence families and disjoint synthetic lexicons. **Every checkpoint scored 0/192 fully correct four-question sentences on its fresh final split.** Validation successes clustered in one connective format, demonstrating severe format sensitivity. This is a research diagnosis only, not a new release; the official V0.3 checkpoint is unchanged. See `RESULTS_V0.11b.md`, `BENCHMARK_V0.11b_PROTOCOL.json` and `benchmarks/v0.11b_frozen_audit.json`.

## V0.12 — Fresh synthetic structural-diversity experiment (research only)

Two CPU experiments compared identical semantic two-event questions rendered in either one fixed or eight varied training formats. With fresh five-letter words and four independent held-out final sentence families, **only seed 1212 showed a small complete-sentence gain: 5/128 diverse versus 0/128 restricted**. Seed 1213 scored 0/128 in both selected arms; its highest-scoring diverse candidate failed old-skill retention. The experiment is **not a model promotion**, and V0.3 remains official. See `RESULTS_V0.12.md` and the frozen `BENCHMARK_V0.12_PROTOCOL.json`. Full machine reports and qualifying weights are preserved as a small incremental backup, not committed to Git.

## V0.13: Balanced rehearsal scheduler and retention audit (no new release)

A code-level audit discovered that the old replay-step indexing starved original `Who?`, earlier grammar `Who?`, and first-position order skills during V0.10/V0.12 training. The corrected scheduler covers all skills, and an equal-update, two-seed diagnostic prevented the old `Who?` regression in both runs. **However**, per-role checks show significant remaining first-actor forgetting despite passing the old aggregate gate; no weights were promoted. See `RESULTS_V0.13.md`, `mentra/rehearsal_policy.py` and `mentra/rehearsal_study.py`. Historical V0.12 training defaults to its original `legacy` schedule for reproducibility. New experiments should explicitly choose the `balanced` schedule **and use per-role retention gates**.
