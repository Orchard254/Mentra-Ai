# artifacts subsystem

**Status:** active.  
**Responsibility:** Persist, validate, and restore checkpoint provenance.

The first maintained implementation is `checkpoints.py`. Contract test: `tests/unit/test_artifacts.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Academy integration:** maintain immutable accepted student checkpoints, candidate child checkpoint/parent checksum, lesson/data version, exam and prior-skill retention evidence, and safe rollback when a new lesson fails. The current checkpoint loader is not an accepted-graduation record.

**Binding policy:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). Do not claim this behavior is implemented until neural integration tests demonstrate it.
