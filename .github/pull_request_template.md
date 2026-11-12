## Program gate and dependency status

- Milestone: G00 / G01 / G02 / G03 / G04 / G05 / G06 / G07 / G08 (select one)
- Gate dependency status and linked issue: 
- Pre-registered independent acceptance criteria / locked baseline and sealed-test boundary:
- Evidence for advance vs exploratory work (do not declare gate passed solely because tests pass):

## Mandatory Academy learning-impact review

- Authoritative contract reviewed: [Mentra Academy](../docs/product/LEARNING_CONTRACT.md)
- Academy stage / lesson ID and prerequisite mastery (or **not a learning PR**):

### Mandatory novice-readiness preflight (ADR 0005)

- First distinguish **encoding/copying** from **learning a transferable pattern**:
- What raw tokens / symbols / notation has THIS student independently demonstrated?
- What does the next example secretly require (English question, digit count, order, case words)?
- Why is the prerequisite checkpoint accepted; show trusted exam and parent SHA, or mark blocked:
- Which **negative shortcut control** (last-symbol copy, constant answer, changed pair or novel label) must be beaten? Is this truly a novel symbol to the student or only novel to the current lesson? Report per-class recalls, balanced accuracy and retention.
- Source of truth: datasets/academy/foundation/lessons.json; K0.P0 copy → K0.P1 SAME/DIFFERENT → K0.P2 JOIN → K0.P3 transforms → K0.P4 relations → K0.A0 order → K0.A1 size → K0.A2 case → K1.
- [ ] Not teaching uppercase/lowercase or English questions as the untrained student's first lesson
- [ ] No claim that a high P0 copy score establishes pattern discovery


- Same-student parent → child checkpoint hashes and proof no weight reinitialization (or N/A):
- Independent new-skill examination, threshold preregistration and held-out scores (or N/A):
- Previously mastered skills before/after; evidence for retention or blocked promotion (or N/A):
- Distinguish exact same-data resume from a new-dataset lesson transition (or N/A):
- Training efficiency: **new-target steps**, all-in previous+current examples, time, teacher/checker/replay and parameter costs (or N/A):
- Prior historical transfer/adaptation results considered and verified from fixed archive (or N/A):

**Never claim Academy graduation because a README changed, a tokenizer encoded letters, old training loss improved, or a zero-step CI job ran.**

## Goal and owner-visible outcome

- Linked task / acceptance criteria:
- User-visible capability or problem fixed:

## Evidence (required)

- Source revision / checkpoint lineage:
- Tests actually executed, commands and results:
- Benchmark and independent held-out eval evidence, if making AI claims:
- Training data provenance and leakage checks:
- Parameter/token/GPU/time/teacher cost:

## Architecture / domain ownership

- Registered domain (see `architecture/modules.json`):
- Canonical source file(s) changed and why:
- Individual subsystem test and integration impact:
- Any new module/manifest change or ADR rationale:

## Safety / review

- [ ] No secrets, raw private data, artifacts, large model binaries or sealed-test leaks committed
- [ ] Source model changes documented in ADR or scoped design
- [ ] Regression and negative tests added
- [ ] No unsupported model capability claims
- [ ] Changes are bounded; archived historical research is untouched
- [ ] Local tests pass, or exact blockers recorded (CI availability != pass)
- [ ] Rollback and checkpoint compatibility explained
- [ ] No unauthorized cloud or API cost incurred
