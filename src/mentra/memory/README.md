# memory subsystem

**Status:** reserved.  
**Responsibility:** Help the ONE native student retain already passed skills after each new curriculum lesson, measure interference and reuse stable representations. This is mandatory learning behavior from K0→K1 onward, not a feature postponed until the advanced five-skill G05 research qualification. **Not yet implemented**.

**Reserved extension point:** the first candidate implementation is `continual.py` and must be created only with a real implementation, independent tests (`tests/unit/test_memory.py`), a documented issue, and an architecture review. No empty Python placeholder modules are permitted.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Owner's contract:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). Future `continual.py` must use same-student checkpoint lineage and recorded before/after old-skill exams; stop promotion on unacceptable forgetting, preserve previous accepted weights and use any replay/adapters only with explicit accounting and evaluation. The no-old-labeled-rehearsal standard is a stronger G05 claim, not a ban on all engineering repair strategies.

**Required responsibility:** retain previously mastered skills during successive lessons, measure interference, reuse earlier knowledge and prevent promotion after unacceptable regression. A separate frozen skill model is a baseline, not automatically integrated continual learning. Reserved; not yet implemented.

**Binding policy:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). Do not claim this behavior is implemented until neural integration tests demonstrate it.
