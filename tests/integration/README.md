# Integration and operator-run verification

The maintained CPU end-to-end command is v2_cli_smoke.py; it is invoked explicitly by .github/workflows/ci.yml. The regular suite also runs with pytest -q tests.

Two additional scripts are operator-run audits, not generic pytest tests:

- verify_academy_data.py --corpus PATH --tokenizer PATH --prior-corpus PATH verifies source-document Git receipts and native split/tokenizer integrity. It requires the exact source corpus and Git objects used to author it; these are not bundled into generic CI.
- verify_v2_backup.py --archive PRIVATE_BACKUP.zip --workdir EMPTY_DIRECTORY performs a read-only, hash-checked restore/inference test against the owner's private checkpoint bundle. The checkpoint archive is intentionally not committed or uploaded to hosted CI.

Run these audits when their exact inputs are available. A missing private artifact is not a passing verification. Do not weaken checks or substitute another checkpoint to make an audit complete.
