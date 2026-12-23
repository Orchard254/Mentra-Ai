# V2 development workflow

**Owner decision, 2026-12-23:** `main` is the sole active development branch.
The previous feature branch is retired for active work; other historical
branches remain evidence, not alternative development tracks.

**Owner decision, 2026-11-15:** V2 is the sole active track. V1 and its F-series
qualification/delivery programs are archived. [AGENTS.md](../../AGENTS.md) governs
routine delivery and supersedes conflicting older process instructions.
[LEARNING_CONTRACT.md](../product/LEARNING_CONTRACT.md) preserves the continuing-
student mission and historical evidence; its archived V1 sequence does not gate V2.

## Routine work

- Start from the latest remote `main` in a clean checkout. Implement and test locally
  without creating a separate remote development branch. An existing user request
  is sufficient scope; an issue and PR are not mandatory.
- Review the diff and run checks appropriate to the change. Agents may self-review
  routine work; no independent-review or milestone gate is required.
- Publish verified commits directly to `main` using a non-force expected-head
  update. Fetch immediately before publishing; reconcile concurrent work and rerun
  affected checks if the head moved. Never bypass repository protections.
- Create a PR only when the owner explicitly requests PR review. Existing requested
  review PRs are not automatically authorized for merging by this policy.
- Report the revision, behavior changed, actual checks and material limitations.

Use local tests and the configured GitHub Actions verification when available. Substantive source
changes should pass the applicable regression suite, `mentra doctor`, full local
suite and build/lint checks. Documentation-only edits need proportionate checks.
Never describe a skipped or unexecuted hosted job as passed CI.

## Learning changes

Continue the accepted V2 student, preserve the frozen tokenizer and checkpoint
lineage, use authorized TRAIN material and keep held-out evaluation separate.
Declare lesson objectives, actual weight updates, optimizer handling, 15% rehearsal,
new-skill results and retention. Failed candidates remain separate from accepted
weights. Code integration is not checkpoint promotion or proof of learning.
No V1/F-series qualification is required to implement or test V2 capabilities.

## Ownership and protection

Agents own code, installation, tests, documentation and routine integration. The
owner handles account access, credentials, hardware, spending and product decisions.
Keep historical V1 code/evidence unchanged, follow existing module ownership, and
never commit secrets or checkpoint binaries. No paid resource use without consent.


## Permanent one-workflow rule

All production lessons use one path: authorized data → native documents → frozen tokenizer → one student → training.language → development and prior-skill retention → independent qualification → one curriculum ledger.

training.continuation prepares a new lesson and calls the shared training.language engine. Exact recovery uses that same engine with the exact saved run state. Neither operation creates another model. Reasoning's phase-balanced loss is an objective option in the shared engine; QUEST/metacognition follows the reasoning stage. Do not add a second trainer, checkpoint schema, production profile, production root or fallback lineage. If a candidate fails, preserve the accepted checkpoint and fix the diagnosed cause within this system.
