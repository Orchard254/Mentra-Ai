# Pre-registered design: subject-tethered chain learning (2026-11-26, NOT RUN)

Status: **design**, not implemented, not run. Owner delegated decisions; no further approval prompts.

## Why this, not another readout or the same binding lesson
Two interventions have now failed with the same signature:
- Adding a subject-conditioned readout over frozen states: adapter train accuracy 0.495, held probe
  0.483 (`BINDING_READOUT_RESULT.md`) — no readable binding signal.
- Continuing the base on two-chain binding rows (`SUBJECT_BINDING_RESULT.md`): binding 0.5042 at
  chance even on familiar strings (`BINDING_PROBE_RESULT.md` Branch A).

So neither reading nor drilling the existing chain format creates subject binding. The format itself
is the problem: in `a is young b; the b is c; the c is in s`, the subject disappears after the first
fact, so tracking it across facts is never cued. Rule 3/6: change the design, not the volume.

## Cross-domain idea generators (not evidence)
- **Pedagogy / linguistics:** filler-gap dependencies are learned when the filler is repeated at each
  gap; the subject must be carried through the chain explicitly.
- **Programming:** pass the subject as an explicit argument to every step of the chain rather than
  relying on implicit coreference.
- **Chemistry:** a tether keeps two reactants in the same local frame long enough to bond; repeating
  the subject tethers every fact to the same entity.

## Design (smallest change to the lesson, no architecture change)
Rewrite the chain facts so **every step repeats the subject**:
```
a is a young b. a's b is a c. a's c is in the s group.
```
Two subjects/two chains in one passage, all four subject×group queries, counterbalanced arrangement
and question rotation as already validated in `--binding`. The model must learn the tethered pattern
from examples; there is no symbolic parser or hardcoded answer.

- Train on tethered chains from fresh subjects/labels (FreshVocab contract, frozen exam vocabulary).
- **Critical control:** exam includes both tethered and untethered phrasings over the same new strings.
  If tethered transfer passes but untethered stays at chance, the tether caused the change; if both
  pass, the skill generalized; if neither, the idea is falsified. This separates mechanism from
  mere exposure.
- Full accepted-skill rehearsal and guard exams; `diagnose_checkpoint --compare` after any run.

## FIXED gates (unchanged bars)
sealed ≥0.95 with per-class ≥0.95; held tethered ≥0.90; held untethered reported (not a gate for
acceptance but a mechanism control); binding ≥0.90; each block/interleaved, chain order and question
position ≥0.90; sanity ≥0.95; all prior retention ≥0.95; letter Δ ≤+0.40; ≥2/3 seeds.
One decisive failure stops the line. No promotion, no ledger write, `c91a3c2d…` frozen.

## Cost / order
Additive `--tether` mode of `scripts/novel_label_lesson.py`; static preflight and example inspection
before any run; one seed at a time. This turn: design only.
