# Mentra AI — checkpoint and report restoration

The GitHub repository keeps reproducible source code, tests, and research summaries. The `.gitignore` intentionally excludes binary `.pt` weights, training JSON reports, and generated datasets. A fresh clone cannot continue the exact trained weights until artifacts are restored.

## Artifact package

Use the accompanying `mentra-ai-v0.7-research.zip`. It contains the complete experimental source and all preserved checkpoint lineages V0.1–V0.7. Extract it; the project root is the enclosed `mentra-ai/` directory. SHA-256 checksums are in `mentra-ai/SHA256SUMS`.

| Version | Model checkpoint | Machine report | Role |
|---|---|---|---|
| V0.3 | `checkpoints/mentra-v0.3.pt` | `reports/qa_v0.3.json` | Official baseline |
| V0.5 | `checkpoints/mentra-v0.5-copy.pt` | `reports/copy_v0.5.json` | Copy research |
| V0.6 | `checkpoints/mentra-v0.6-span.pt` | `reports/span_v0.6.json` | Span extraction research |
| V0.7 | `checkpoints/mentra-v0.7-syntax.pt` | `reports/syntax_v0.7.json` | Syntax research (NOT promoted) |

V0.7 checkpoint SHA-256: `0a4740ac08e25fa8f6cbb8dc61acfae4359f4de4d3b5eba8c8d927743eed2cfe`

## Instructions for a coding agent

Restore checkpoint artifacts and V0.2 generated data from the archive into the corresponding paths of a cloned `Orchard254/Mentra-Ai` repository. Run:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m mentra.syntax_diagnostics --checkpoint checkpoints/mentra-v0.7-syntax.pt
```

Use `torch.load(..., weights_only=True)` only with trustworthy checkpoints. Never overwrite the official V0.3 model during experiments. New weights should always be stored under a new research filename.

**The ZIP is a ChatGPT research artifact, not a GitHub-hosted release.** For fully autonomous agents, move this archive to a durable private artifact store or GitHub release using explicitly authorized upload tooling, rather than assuming these binaries are available from a fresh GitHub clone.

## V0.8 update

V0.8 has two research **component-diverse** checkpoints and two restricted-template controls. These are **not promoted** over the official V0.3 model. All continue from the verified V0.7 SHA-256 `0a4740ac08e25fa8f6cbb8dc61acfae4359f4de4d3b5eba8c8d927743eed2cfe`.

- `checkpoints/seed808/mentra-v0.8-compositional.pt` — SHA-256 `7e8cbebe24e99bacd3df6dc5cd5c3f3ad438c580ef8935b0041f50973641dde0`
- `checkpoints/seed809/mentra-v0.8-compositional.pt` — SHA-256 `5b1cd832807895b7cc68b8ca9a4b9343d28858e80b950dd52774d13597e2f4df`
- `reports/compositional_v0.8_seed808.json` and `reports/compositional_v0.8_seed809.json` — original machine records.

The full `mentra-ai-v0.8-research.zip` archive contains earlier checkpoints, code, data, V0.8 results and a new SHA256SUMS manifest. **This archive is delivered separately in the conversation and is not hosted by GitHub.** Restore into a fresh repository clone if continuing training from these exact weights.

## V0.9 research artifact handoff

`mentra-ai-v0.9-research.zip` includes V0.3, V0.5, V0.6, V0.7 and V0.8 checkpoint lineage plus **V0.9 seed-910 and seed-911 fixed/diverse research weights**, JSON reports, the exploratory seed-909 negative trial, tests, source and a SHA-256 manifest. The standard checkpoint files live at `checkpoints/seed910/mentra-v0.9-{fixed,diverse}.pt` and `checkpoints/seed911/mentra-v0.9-{fixed,diverse}.pt`. They are **not stored on ordinary GitHub `main`** and must be restored from the archive before continuing those exact weight states. The official checkpoint is still `checkpoints/mentra-v0.3.pt`; do not confuse research weights with a promoted model.

## V0.10 checkpoint update

New experiment code: `mentra/contrastive_curriculum.py`, with integrity checks in `tests/test_contrastive_curriculum.py`. Corrected research weights are `checkpoints/seed1012/mentra-v0.10-{ordinary,contrastive}.pt` and `checkpoints/seed1013/mentra-v0.10-{ordinary,contrastive}.pt`; the machine reports are `reports/contrastive_v0.10_seed1012.json` and `reports/contrastive_v0.10_seed1013.json`. Exploratory reports/checkpoints for seeds 1010 and 1011 are also retained for transparency. The full lineage, reports and checksums are supplied separately as `mentra-ai-v0.10-research.zip`, not in GitHub. **V0.3 remains the official stable checkpoint**. New agents should read `RESULTS_V0.10.md` before deciding whether to build on any V0.10 research weights.

## V0.11 infrastructure: incremental artifact policy

The verified `mentra-ai-v0.10-research.zip` is the current **full-lineage recovery baseline**. A second historical v0.9 full archive is also preserved in the user's ChatGPT Library folder `Mentra Research Artifacts`; neither is required to be copied into new experiment ZIPs. They remain external files, not available automatically from a fresh GitHub checkout.

New experiments should use `python -m mentra.workflow run` for measured execution, and `python -m mentra.workflow bundle` to preserve **only** their new checkpoints, JSON reports and run metadata. Each bundle includes a SHA-256 hash of the existing source checkpoint, not the source weight itself. `python -m mentra.workflow verify ARCHIVE.zip --root .` checks both new file hashes and the referenced source checkpoint when present. See `WORKFLOW.md` for the full procedure.

A delta bundle is **not standalone**: keep an independently verified full baseline and any intermediate deltas required for recovery. Upload verified milestone bundles to an authorized persistent store, without overwriting or deleting the full-lineage backups prematurely. The workflow tool does not automatically perform uploads, merging or checkpoint promotion.

## V0.12 incremental handoff

V0.12 starts from `checkpoints/seed1012/mentra-v0.10-contrastive.pt` and `checkpoints/seed1013/mentra-v0.10-contrastive.pt` in the existing full V0.10 Library recovery archive. The source SHA-256 values and frozen protocol are recorded in `RESULTS_V0.12.md`. Only two new research weights were retained by validation/retention selection: `checkpoints/seed1212/mentra-v0.12-diverse.pt` (step 100) and `checkpoints/seed1213/mentra-v0.12-restricted.pt` (step 400). No other V0.12 model is promoted or preserved as a new checkpoint. The incremental ZIP stores those new weights, source hashes, protocol, machine reports and checksums; it is **not standalone** without the V0.10 Library archive. Do not reuse exposed V0.12 final data for tuning.

## V0.13 diagnostics: no new checkpoint archive required

`RESULTS_V0.13.md` and `mentra/rehearsal_policy.py` document a scheduling defect in historical V0.10/V0.12 replay. The optional `replay_policy="legacy"` argument in `mentra.transfer_curriculum.train_arm` is the **unchanged default**, preserving historical reproducibility. The corrected `balanced` mode is used by `mentra.rehearsal_study` for a 160-step matched-input diagnostic on **already exposed** V0.12 validation only. No new model weights are produced or promoted, and no redundant Library ZIP is necessary. The frozen `BENCHMARK_V0.13_DIAGNOSTIC_PROTOCOL.json` and `RESULTS_V0.13.md` are committed to GitHub; raw machine reports can be recreated from the V0.10 full-history Library checkpoint backup. Do not substitute these short diagnostic weights or claims for a new independent test.

## V0.14: no new weights or full backup

`BENCHMARK_V0.14_PROTOCOL.json`, `RESULTS_V0.14.md`, `benchmarks/v0.14_pilot.json`, `mentra/retention_transfer_v014.py` and `tests/test_retention_transfer_v014.py` are stored in GitHub. The 40-step V0.14 pilot selected **no new checkpoint** and did not evaluate independent final-test formats. All previously verified V0.10 full-history and V0.12 incremental research backups remain in ChatGPT Library `Mentra Research Artifacts`. Do not create a V0.14 binary bundle or claim that a research V0.14 checkpoint was promoted. Reproduce the pilot only from a trusted, hash-matched V0.10 source. The V0.12 legacy replay default remains intact; the new policy and per-role guard are opt-in.

## V0.15 — No new checkpoint required

The V0.15 gradient audit and V0.15b post-hoc small-step calibration use existing verified V0.10 research checkpoint binaries (`checkpoints/seed1012/mentra-v0.10-contrastive.pt` and `checkpoints/seed1013/mentra-v0.10-contrastive.pt`) without changing them. The frozen protocols, source, test files, reports and raw machine-readable diagnostics are versioned in GitHub. No new checkpoint was selected or saved, and **no extra Library ZIP** was produced. Restore `mentra-ai-v0.10-research.zip` from `Mentra Research Artifacts` to rerun the audit exactly. See `RESULTS_V0.15.md` and do not treat a virtual SGD perturbation as trained model weights.
