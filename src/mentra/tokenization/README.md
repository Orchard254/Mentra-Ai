# tokenization subsystem

**Status:** active.  
**Responsibility:** Convert raw text to and from deterministic token IDs.

The first maintained implementation is `byte.py`. Contract test: `tests/unit/test_tokenization.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.
