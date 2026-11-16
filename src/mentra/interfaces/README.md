# interfaces subsystem

**Status:** active.  
**Responsibility:** Expose stable CLI and future versioned service adapters.

The first maintained implementation is `cli.py`. Contract test: `tests/unit/test_interfaces.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.
