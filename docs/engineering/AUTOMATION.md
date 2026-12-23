# AI-agent execution and operational autonomy

**Agent startup contract:** [AGENTS.md](../../AGENTS.md) and the current [learning contract](../product/LEARNING_CONTRACT.md). Continue the existing accepted V2 student using the owner-approved curriculum. Do not restart historical K0/K1 experiments or initiate training without the applicable reviewed plan.

The source repository is **prepared for autonomous coding agents**, but instructions alone do not create an always-on agent. A connected, authorized agent execution service must run the workflow. See [MENTRA-004](https://github.com/Orchard254/Mentra-Ai/issues/41).

## Intended execution sequence

1. An issue defines outcome, acceptance checks, scope, risks, external dependencies, and budget limits. For any learning PR, the issue defines Academy stage and prerequisites, unseen exam, previous-skill retention, source checkpoint lineage, trainer data-transition protocol and accepted/rollback criteria.
2. A coding agent reads `AGENTS.md` and applicable ADRs, starts from the latest remote `main`, implements and verifies code locally, and records evidence.
3. Verify the source diff, security, tests, training data/protocol integrity, cost disclosures and rollback. Publish verified changes directly to `main` with an expected-head check. Routine changes do not require a PR or separate reviewer; learning qualification is unchanged.
4. Agents update docs and progress; runtime artifacts are hash-verified and stored in an authorized persistent location, never silently committed as opaque weights.
5. If new GPU/cloud resources, paid teacher services, or account-scoped API keys are required, only the owner handles authorization. The agent automates the remaining steps.

## What currently works

- GitHub is connected and can host issues, branches, PRs, reviews and source changes.
- The native Python/PyTorch source includes disposable smoke checks, a CLI, exact checkpoint recovery and a shared new-dataset continuation path. Code checks establish infrastructure behavior, not production learning or curriculum graduation.
- GitHub CI is configured for `main`. Use local checks and hosted checks when available; record exact revision, actual results and skipped jobs. Do not authorize payment.

## Still requiring implementation

- Connect a coding agent/runner to the GitHub issue queue with least-privilege credentials; choose the provider after checking available supported options and billing implications.
- Demonstrate safe issue-to-verified-main delivery and preserve the audit log.
- Automate checkpoint backups/restore verification in an authorized storage destination, without making the GitHub repository public.
- Approve paid training only after scientific justification and explicit owner authorization.

No document should imply that GitHub Actions itself provides ongoing AI developers or automatic training. Engineering autonomy is a measurable system deliverable, not a promise.
