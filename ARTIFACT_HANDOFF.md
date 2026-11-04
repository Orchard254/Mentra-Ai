# Mentra checkpoint and report handoff

**Important:** A fresh GitHub clone has the training code and Markdown research summaries, but **does not** contain model checkpoint binaries or original experiment JSON reports.

The repository's `.gitignore` excludes `checkpoints/`, `reports/`, `*.pt`, and generated data. These files were saved outside Git as experiment artifacts.

## Required files for training continuation

| Research version | Weights | Original JSON report | Status |
|---|---|---|---|
| V0.3 | `checkpoints/mentra-v0.3.pt` | `reports/qa_v0.3.json` | **Official general-student baseline** |
| V0.5 | `checkpoints/mentra-v0.5-copy.pt` | `reports/copy_v0.5.json` | Copying-specialist experiment |
| V0.6 | `checkpoints/mentra-v0.6-span.pt` | `reports/span_v0.6.json` | Unseen-span extraction experiment |

The **model checkpoints still exist** in the project's original artifact bundle, named `mentra-checkpoints-reports-handoff.zip` in the owner's ChatGPT handoff. The bundle also includes V0.1 and V0.2 lineage checkpoints, generated V0.2 text splits, and SHA-256 checksums. **This file is not hosted in GitHub.** The owner or authorized coding agent must provide/download the ZIP separately and unpack it into the repository root.

## Restore onto a newly cloned repository

```bash
# Inside the cloned Orchard254/Mentra-Ai repository:
unzip -o /path/to/mentra-checkpoints-reports-handoff.zip
python -m pip install -r requirements.txt
python -m pytest -q
python -m mentra.generate --checkpoint checkpoints/mentra-v0.3.pt --prompt 'The farmer' --tokens 50
```

Verify SHA-256 checksums against the `SHA256SUMS` file in the ZIP. Then the agent may inspect the JSON reports and run further training from a chosen source checkpoint. Checkpoint loading must use trusted files and `torch.load(..., map_location='cpu', weights_only=True)`.

### Primary checkpoint hashes (SHA-256)

- `mentra-v0.3.pt`: `a9c834e4b8a7bbb593f51e086eb860b8f9dba5e5caa819732c05f0786062438f`
- `mentra-v0.5-copy.pt`: `536157727937b30a44841dd54c55d300f15441c702d4a3a55724a031ad0cc672`
- `mentra-v0.6-span.pt`: `e06ae68826655f1a552f8c590e7885e3dba67af272a6b623861adcc9e6f549f4`

## Can an agent proceed without the bundle?

**Yes, for coding, testing, architecture review, or training from random initialization.** The project has commands for recreating earlier milestones in `README.md` and the module CLIs.

**No, not for resuming the exact previously trained weights.** It would have to regenerate the full checkpoint lineage or obtain the original binary weights. Re-running training may produce different outcomes due to hardware and framework versions.

Do not silently substitute newly trained weights for the original checkpoint while claiming previously reported results are reproduced. Preserve the official V0.3 checkpoint; new models should use distinct output filenames.

For long-term agent operation, publish checksummed checkpoint bundles to an access-controlled artifact store or GitHub Release instead of committing repeatedly changing binary weights into normal Git history.


## V0.7 update

The V0.7 **research-only** checkpoint is `checkpoints/mentra-v0.7-syntax.pt` (SHA-256: `0a4740ac08e25fa8f6cbb8dc61acfae4359f4de4d3b5eba8c8d927743eed2cfe`). Its JSON reports are `reports/syntax_v0.7.json` and `reports/syntax_v0.7_diagnostic.json`.

These binary and machine-generated files are distributed in the ChatGPT archive `mentra-ai-v0.7-research.zip`, **not** in the Git repository. The archive includes the earlier checkpoints, generated data, source code, tests, and checksums. Extract the archive contents into a clean working directory and use the `mentra-ai` subdirectory as the project root. Always verify SHA-256 before continuing training; do not claim the archive has been uploaded to GitHub.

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
