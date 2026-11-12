# data subsystem

**Status:** active.  
**Responsibility:** Verify, partition, deduplicate, and trace licensed training data.

The first maintained implementation is `corpus.py`. Contract test: `tests/unit/test_data.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Academy integration:** organise verifiable training material by prerequisite-tagged lesson (K0 alphabet first), and independently split train/diagnostic/validation/sealed exams with generator-seed, template and answer leakage controls. Current corpus utility is basic infrastructure, not a teaching curriculum.

**Binding policy:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). Do not claim this behavior is implemented until neural integration tests demonstrate it.
