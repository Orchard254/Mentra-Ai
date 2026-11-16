# curriculum subsystem

**Status:** partial implementation.  
**Current responsibility:** Own the V2 development acceptance ledger, including checkpoint lineage and before/after retention evidence. It does not yet implement the complete Academy prerequisite graph or lesson-selection service.

\`planner.py\` verifies development acceptance records, parent/child checkpoint identity, and retention results. It is not a replacement for the binding Academy curriculum and does not certify V1 mastery.

The adaptive teacher currently receives a typed \`CurriculumContext\` containing the active objective, prerequisite graph and curriculum-owned mastery criteria. A later curriculum-planning integration must construct that context from the authoritative lesson plan without exposing sealed assessment data to the teacher.

**Reserved future work:** full prerequisite-aware lesson planning, concept diagnostics, remedial sequencing and competency-based promotion. The teacher may recommend an advance, but the progression/evaluation mechanism remains the authority for acceptance.

Agents: follow \`AGENTS.md\` and \`docs/architecture/MODULES.md\`; no empty Python placeholders, numbered files or import-time network/filesystem side effects.

See the [Academy learning contract](../../../docs/product/LEARNING_CONTRACT.md) and [Teacher Contract](../../../docs/product/TEACHER_CONTRACT.md).
