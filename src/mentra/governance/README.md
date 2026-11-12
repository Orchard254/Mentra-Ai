# governance subsystem

**Status:** reserved.  
**Responsibility:** Enforce model/data licensing, secrets and approval boundaries.

**Reserved extension point:** the first candidate implementation is `policy.py` and must be created only with a real implementation, independent tests (`tests/unit/test_governance.py`), a documented issue, and an architecture review. No empty Python placeholder modules are permitted.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.
