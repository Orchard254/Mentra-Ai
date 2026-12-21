# curriculum subsystem

**Status:** active (V2 development-acceptance ledger).  
**Responsibility:** Maintain hash-verified parent/child checkpoint lineage, preregistered development-loss and prior-skill retention decisions, and explicit candidate acceptance/rejection. The current planner is a development acceptance ledger; it does not certify general mastery or open sealed evaluations.

`planner.py` is the canonical implementation and is covered by `tests/unit/test_curriculum.py`. It validates checkpoint identity, parent continuity, candidate improvement and declared retention coverage. Academy-specific task qualification remains a separate evidence input and cannot be inferred from development loss alone.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Owner's contract:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). When activated, `planner.py` must plan per-competency lessons and consult read-only independent exam/retention results; it must never read sealed tests or mark exposure as mastery. The 95% K0 per-family target is a proposal to preregister, not a score.

**Teaching progression:** worked examples → guided partial answers → independent transfer tests → competency exam. Once a prerequisite has repeatedly demonstrated mastery, use it in harder lessons instead of repeating basic drills; monitor retention with lightweight exams, then assign targeted remediation on evidenced regression. Permit different well-structured explanations for the same concept. Full specification: [Academy contract](../../../docs/product/LEARNING_CONTRACT.md).
