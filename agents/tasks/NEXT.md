# Mentra delivery queue (GitHub issues are the operational source of truth)

## Program scope and current gate

**Strategic program:** [Issue #46](https://github.com/Orchard254/Mentra-Ai/issues/46) · [Nine milestone gates](../../docs/product/DELIVERY_PLAN.md) · [Machine-readable evidence/dependency contract](../program.json). These goals are not additional source folders. An agent must declare the gate in each PR and attach the independently checked graduation evidence before moving to the next unblocked gate.

**G00 is currently NOT passed.** [Issue #45](https://github.com/Orchard254/Mentra-Ai/issues/45) requires verifiably executed tests (trusted agent runtime is accepted while GitHub Actions credits are exhausted) and protected `main`; [Issue #41](https://github.com/Orchard254/Mentra-Ai/issues/41) requires a real connected AI coding runner. Until those controls pass, work remains subject to supervised review. Specifications and safe local development for [G02 / #39](https://github.com/Orchard254/Mentra-Ai/issues/39) may proceed but do not skip the merge/release protection gate.

**Program rule:** One small issue/PR at a time, explicit success measurements and negative results, two distinct failed research approaches then independent design review, no paid resource use without authorization. Product and research have separate qualification tracks; a useful product beta may not claim G08 achievements.

## Completed — foundation, 2026-11-12

- **MENTRA-001:** clean professional native model package, checkpointed training and exact same-protocol CPU resume, independent inference, CLI, tests, agent rules and fixed historical research snapshot. Source is merged into `main` as [PR #38](https://github.com/Orchard254/Mentra-Ai/pull/38). This is engineering readiness, not useful general-purpose intelligence.

## Priority 1 — real AI-agent execution

[**MENTRA-004 / Issue #41**](https://github.com/Orchard254/Mentra-Ai/issues/41): connect an authorized issue → code → tests → review → PR pipeline. Demonstrate an actual autonomous coding change with audit/rollback. **Do not assume that adding AGENTS.md runs agents automatically.** User actions: only external authorization or spending approvals.

## Priority 2 — model data and capability baseline

[**MENTRA-002 / Issue #39**](https://github.com/Orchard254/Mentra-Ai/issues/39): curate small licensed and diverse train/diagnostic/val/test sets with provenance and leakage controls, then train/evaluate real text-language capabilities on the native student from scratch. Report sample/compute/time costs and failures. Do not spend cloud money without authorization.

## Priority 3 — adaptive teaching against matched controls

[**MENTRA-003 / Issue #40**](https://github.com/Orchard254/Mentra-Ai/issues/40): controlled prerequisite learning, independently verified answers, diagnostic targeted lessons, untouched final tests, matched fixed/random baselines and honest total-cost accounting. Results are research evidence, not automatic model promotion.

## Review cadence

One small PR per issue or bounded issue subsection. Update linked issue after a verified merge. Keep progress tied to **working student capability**, not numbers of commits or papers. If GitHub-hosted CI is unavailable, report that separately and run all required local checks. Preserve archived evidence at fixed SHA `606169f40461ac0fc3e27b7f38beade5edcd1df1`.
