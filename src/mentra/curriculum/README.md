# curriculum subsystem

**Status:** reserved.  
**Responsibility:** Own the required Academy prerequisite graph and mastery-led lesson sequence (K0 alphabet → K1 blending → K2 meanings/relations → sentences/paragraphs and later subjects), including diagnostic/remedial choices and promotion prerequisites. **Not yet implemented**; the contract is mandatory product behavior, not optional research.

**Reserved extension point:** the first candidate implementation is `planner.py` and must be created only with a real implementation, independent tests (`tests/unit/test_curriculum.py`), a documented issue, and an architecture review. No empty Python placeholder modules are permitted.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Owner's contract:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). When activated, `planner.py` must plan per-competency lessons and consult read-only independent exam/retention results; it must never read sealed tests or mark exposure as mastery. The 95% K0 per-family target is a proposal to preregister, not a score.

**Teaching progression:** worked examples → guided partial answers → independent transfer tests → competency exam. Once a prerequisite has repeatedly demonstrated mastery, use it in harder lessons instead of repeating basic drills; monitor retention with lightweight exams, then assign targeted remediation on evidenced regression. Permit different well-structured explanations for the same concept. Full specification: [Academy contract](../../../docs/product/LEARNING_CONTRACT.md).
