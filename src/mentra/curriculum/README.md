# curriculum subsystem

**Status:** Active prerequisite-stage planner only. The prerequisite graph is authoritative in [lessons.json](../../../datasets/academy/foundation/lessons.json), validated by planner.py and tested in tests/unit/test_curriculum.py. This is a real defensive implementation, **not** a claimed full curriculum/teacher/remediation engine.

**Owner-directed learning order:** K0.P0 raw-symbol copy calibration → K0.P1 repetition/alternation contrasts → K0.P2A alphabet inventory/order → K0.P2B cardinality 26 with taught notation → K0.P3 case mapping → K1 ordered combination. Each step starts at the student’s previously **demonstrated** level. No natural-language question is an acceptable novice task before the question vocabulary itself has been taught.

**Fail-closed state:** only P0 can be trained. No sealed promotion examiner, cryptographically verified accepted parent, old-skill retention gate, or later-stage continuation exists yet. Public diagnostic results do not unlock later stages. An encoder's capacity to represent "A" is not evidence of understanding A.

**Agent policy:** follow AGENTS.md, the [Academy contract](../../../docs/product/LEARNING_CONTRACT.md), [ADR 0005](../../../docs/architecture/adr/0005-novice-pattern-prerequisites.md), and docs/architecture/MODULES.md. Do not introduce numbered source files or silently change prerequisites.
