# Supplementary background: the fresh-start lineage study (disposed)

Before the preserved checkpoint was available on this machine, a fresh-start
run was executed (see agents/tasks/LOCAL_HANDOFF.md for the later decision):
three freshly initialized students (seeds 42/43/44, identical data) trained
with the corrected exercises. v1 used a mis-specified 1.0 reproduction gate;
v2 amended it (before any comparison measurement) to the merged 0.95 standard.

Outcome: all three lineages learned engine/copy_symbol/copy_sequence and
single-symbol reproduction, and **all three failed the corrected position1
gate** — seed 42: 0.9219 (above the 0.75 shortcut ceiling, two validation
examples short of mastery), seed 43: 0.5156 (chance), seed 44: 0.6875.
Initialization variance dominated outcome on identical data. The experiment
added no actionable path for the preserved lineage; its v1/v2 bulk output
(output/.pt files and report JSONs) was **disposed** per owner decision
2026-11-12 as non-serving dead-end evidence. The durable finding is kept here:
a single-seed success on this lesson would prove nothing; the corrected data
alone does not guarantee acquisition by an arbitrary initialization.

The preserved-checkpoint remediation (same PR) supersedes this study for
progress purposes: the preserved student reached 64/64 after one bounded
lesson, with prior skills retained at 1.0.
