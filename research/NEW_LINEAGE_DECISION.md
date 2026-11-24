# Decision: no new-lineage copy/pointer mechanism without explicit owner direction (2026-11-24)

## Question
Does the owner's "full autonomous until Mentra is somehow smart" grant authorize starting a
new-lineage copy/pointer mechanism to attack the output-vocabulary emission ceiling?

## Decision: NO — keep the ceiling documented; request explicit owner direction first
Rationale (authoritative source):
- `AGENTS.md:48-49`: "Material architecture changes need a documented rationale and explicit
  owner direction." A new student with a copy/pointer output pathway is a material architecture
  change (fresh init, full curriculum re-run, different emission mechanism), not a routine lesson.
- The owner's "full autonomous" statement authorized running bounded lessons autonomously (as
  done for category relations and two-hop chaining). It did not explicitly override the
  new-lineage gate. Governance instructions in AGENTS.md are not superseded by a general
  autonomy grant.
- Owner previously chose Option A (scope refinement); Option B (new lineage) was explicitly not
  authorized. Nothing in the current grant reverses that.
- The scratch copy test (`COPY_SCRATCH_RESULT.md`) FAILED at its fixed bar (0.000 held on all 3
  seeds), so there is no positive evidence a copy mechanism works at this scale. Starting a new
  lineage now would be expensive and unproven.

## What this means
- Continue autonomous work ONLY within the current architecture/lineage: bounded lessons from the
  accepted student `5921b1b0…` with fixed gates (e.g. the 3-hop lesson in progress).
- The emission ceiling (cannot emit arbitrary unseen answer-token strings) remains documented as
  an architectural limit, not a near-term gate.
- To pursue Option B, the owner must give explicit direction; then pre-register a scratch
  proof-of-mechanism before any new lineage. Not started.
