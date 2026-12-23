# Instructions to repository coding agents

Read [AGENTS.md](../AGENTS.md) first. The owner's 2026-11-15 policy makes **V2 the
only active development track** and archives V1/F-series development without
removing its code, tests, accepted records or research evidence.

Start from the latest remote `main`, verify locally, then publish routine work
directly to `main` with a non-force expected-head update. Do not create or resume
other development branches unless the owner explicitly requests an exception. No mandatory PR, independent reviewer or historical
milestone gate. Create a PR only when the owner explicitly requests PR review.
Do not automatically merge existing review-requested PRs or bypass protections.

See [WORKFLOW.md](../docs/engineering/WORKFLOW.md) and the current scope note in
[LEARNING_CONTRACT.md](../docs/product/LEARNING_CONTRACT.md). Continue the accepted
V2 student; preserve frozen tokenizer, checkpoint integrity and held-out/retention
checks. Do not restart the model, expand V1, fabricate learning or claim skipped
CUDA/hosted-CI checks passed. Agents write the code; the owner supplies only missing
external authorization, credentials, hardware or spending decisions.
