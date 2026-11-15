# V2 source publication correction — 2026-11-15

Scope: correction request on PR #154, propagated through #155 and #156. Existing
model, tokenizer, accepted weights and V1/F1 evidence are not changed. The
integration supervisor owns review/merge; this work does not merge or modify main.

## Root cause and correction

The `.gitignore` entry `artifacts/` matched directories at every depth, including
`src/mentra/artifacts/`. Existing tracked V1 files stayed tracked, but the newly
written V2 `language.py` was ignored by ordinary `git add`. Earlier local tests
ran with that ignored file. The source-only publication diff omitted it, so the
published branch was incomplete despite those local passes. A fresh clone of
original PR #154 at `926a56d6836777d7bbef304bccfc113a64b4f555` reproduces
`ModuleNotFoundError: No module named 'mentra.artifacts.language'` during pytest
conftest loading (exit 4). The old logs are preserved as historical local results,
not proof that the published commits passed. New correction evidence supersedes
that inference.

Anchor the generated-output rule to `/artifacts/`. Add the actual V2 artifact
module to tracked source, retaining the original `mentra-native-v2` schema,
serialized weight fingerprint algorithm, tokenizer snapshot and checkpoint
filenames. Strengthen tensor/config/tokenizer/digest/AdamW recovery validation;
load only with `weights_only=True`. Checks do not silently rewrite a checkpoint.

Writes remain atomic and preserve old checkpoints. A directory write lock protects
cooperating writers; step files cannot be overwritten. Publish latest only after
checkpoint bytes are durable. Interrupted tensor writes clean temporary files;
a pointer failure leaves the previous pointer unchanged and the new complete
checkpoint as a recoverable orphan. Invalid paths, symlink escapes, pointer hashes
or mismatched pointer metadata are rejected. A stale write lock after process
termination intentionally fails closed; remove it only after verifying there is
no active writer and validating the last checkpoint. No automatic overwrite or
accepted-pointer repair is attempted.

## Regression checks and source audit

- Every maintained Python source must be tracked, including ignored files.
- Runtime imports and local lazy imports must resolve inside the checkout.
- An artifacts source path must not be ignored; root generated output remains
  ignored. All existing domain registry/layout/preservation checks still run.
- Real neural state tests cover save/load, exact restore/recovery, wrong schema,
  tokenizer/digest/shape/optimizer tampering, safe loading, write interruption,
  pointer interruption/traversal/metadata, locks and overwrite refusal.
- `tests/integration/v2_cli_smoke.py --workdir NEW_DIRECTORY` exercises disposable
  CLI train/recover/generate, plus continuation/evaluation where implemented by
  the respective stacked stage. It never uses an accepted canonical checkpoint.
- `tests/integration/verify_v2_backup.py --archive ORIGINAL_ZIP --workdir NEW_DIRECTORY`
  validates every manifest member, restores the three recorded native checkpoints
  read-only, checks hashes and deterministic inference, and verifies sentence
  acceptance/story rejection without promotion or training. It never rewrites
  the original ZIP or changes Library content.

## Verification and integration order

Correct the existing training branch first; merge that correction into the
existing continuation branch, then merge the corrected continuation into the
existing evaluation branch. These are ordinary descendant commits, not force
pushes or a separate implementation. PR #154 targets main after its earlier
foundation dependencies have merged; #155 and #156 retain their stacked bases.

For each corrected published head, use a new clone/checkout with only tracked
source, an isolated editable installation and preinstalled CPU dependencies.
Assert imported package locations, run the full pytest suite, doctor, build and
focused V2 lint. Check that built wheel/sdist contain every maintained source and
import the installed wheel outside the source tree. Run CLI smoke and backup
compatibility; record exact public HEAD/tree, commands, runtime, exit codes and
logs under `research/v2-integration-correction/` and in PR handoff comments.

Shared CPU dependency packages are allowed, but an older checkout's editable
Mentra package may never supply a missing module. The runtime import audit catches
such leakage. GitHub Actions is credit-blocked; all evidence is local Linux CPU,
not a hosted pass or a claim of Windows execution. No canonical student or
frozen tokenizer is initialized, refitted, migrated or overwritten by this repair.
