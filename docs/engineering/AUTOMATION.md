# AI-agent execution and operational autonomy

The source repository is **prepared for autonomous coding agents**, but instructions alone do not create an always-on agent. A connected, authorized agent execution service must run the workflow. See [MENTRA-004](https://github.com/Orchard254/Mentra-Ai/issues/41).

## Intended execution sequence

1. An issue defines outcome, acceptance checks, scope, risks, external dependencies, and budget limits.
2. A coding agent reads `AGENTS.md` and applicable ADRs, creates an isolated branch, implements code and tests, runs local/CI checks and records evidence.
3. A separate reviewing agent verifies source diff, security, tests, training data/protocol integrity, cost disclosures and rollback. Merge if warranted; failure generates a follow-up issue rather than a success claim.
4. Agents update docs and progress; runtime artifacts are hash-verified and stored in an authorized persistent location, never silently committed as opaque weights.
5. If new GPU/cloud resources, paid teacher services, or account-scoped API keys are required, only the owner handles authorization. The agent automates the remaining steps.

## What currently works

- GitHub is connected and can host issues, branches, PRs, reviews and source changes.
- Source runs locally in Python/PyTorch with 12 passing functional tests, one CLI, checkpoint resumption and preflight.
- GitHub CI workflow is configured, **but recent jobs executed zero steps due to missing runners**. This is not a passed hosted CI run.

## Still requiring implementation

- Connect a coding agent/runner to the GitHub issue queue with least-privilege credentials; choose the provider after checking available supported options and billing implications.
- Demonstrate one safe issue-to-PR workflow with a second independent review and audit log.
- Automate checkpoint backups/restore verification in an authorized storage destination, without making the GitHub repository public.
- Approve paid training only after scientific justification and explicit owner authorization.

No document should imply that GitHub Actions itself provides ongoing AI developers or automatic training. Engineering autonomy is a measurable system deliverable, not a promise.
