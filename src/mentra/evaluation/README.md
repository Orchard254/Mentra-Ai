# evaluation subsystem

**Status:** active.  
**Responsibility:** Read-only capability metrics and leakage-safe validation.

The first maintained implementation is `metrics.py`. Contract test: `tests/unit/test_evaluation.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Academy integration:** preregister unseen per-competency promotion tests, track new-skill acquisition and every previously accepted skill before and after each new lesson; explicitly block promotion on retention failure. Current byte metrics are not K0 letter mastery examinations.

**Binding policy:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). Do not claim this behavior is implemented until neural integration tests demonstrate it.

**Readiness probe:** `readiness.py` classifies a readiness run as failed training, memorisation only, or learned mapping. It compares against an analytic constant-label control, requires terminated answers and fails closed when a measurement is missing.

**Failure diagnosis:** `diagnosis.py` names why a lesson attempt failed - failed training, teaching not reproduced, memorisation without generalisation, or forgetting of a previously mastered skill - using measured splits and measured drops against the parent. A skill the parent never mastered is reported as never learned, never as forgotten. The caller must declare the prior-skill inventory it is covering; the retention records must cover it exactly, and a missing, duplicated or unmarked record yields `retention_not_measured` rather than a pass.
