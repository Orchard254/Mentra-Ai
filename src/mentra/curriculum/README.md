# curriculum subsystem

**Status:** Active prerequisite-stage planner only. The prerequisite graph is authoritative in [lessons.json](../../../datasets/academy/foundation/lessons.json), validated by planner.py and tested in tests/unit/test_curriculum.py. This is a real defensive implementation, **not** a claimed full curriculum/teacher/remediation engine.

**Owner-directed learning order:** K0.P0 copying → K0.P1 SAME/DIFFERENT → K0.P2 ordered JOIN → K0.P3 REVERSE/REPEAT → K0.P4 symbolic relations → K0.A0 alphabet order → K0.A1 alphabet size 26 → K0.A2 uppercase/lowercase → K1 words. Each step starts at the student’s previously **demonstrated** level. No natural-language question is an acceptable novice task before the question vocabulary itself has been taught.

**Fail-closed state:** Only P0 is available as an origin candidate; P1 can run solely as an explicitly research-only trial from the same P0 weights, never as accepted lesson advancement. No sealed promotion examiner, cryptographically verified accepted parent, old-skill retention gate, or later-stage continuation exists yet. Public diagnostic results do not unlock later stages. An encoder's capacity to represent "A" is not evidence of understanding A.

**Agent policy:** follow AGENTS.md, the [Academy contract](../../../docs/product/LEARNING_CONTRACT.md), [ADR 0005](../../../docs/architecture/adr/0005-novice-pattern-prerequisites.md), [ADR 0006](../../../docs/architecture/adr/0006-relational-foundations-before-language.md), and docs/architecture/MODULES.md. Do not introduce numbered source files or silently change prerequisites.
