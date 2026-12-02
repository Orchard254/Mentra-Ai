# What the learning contract requires that V2 has not measured

Derived by reading `LEARNING_CONTRACT.md` and `TEACHER_CONTRACT.md` after a
session of user-guided reasoning. The user's prompts (generalize, find patterns,
code proves the idea, put yourself in the student's shoes, solve forgetting from
first principles) pointed toward requirements already written in the contract
that I had been rediscovering piecemeal through measurement.

## 1. Positive transfer — the central unmeasured claim

`LEARNING_CONTRACT.md` §74: *"test whether the K0-competent student acquires K1
with fewer new-lesson examples/steps or better transfer than matched scratch and
relevant-control students. Separately count all K0+K1 teaching... costs.
Positive transfer is a measured result, not a guaranteed consequence."*

Everything accepted so far proves **accumulation**: each lesson passes its own
held-out exam and retains old skills. Nothing proves that prior learning makes
the next skill **faster to acquire**. A student that memorizes 15 unrelated
lookups would pass every gate we have. This is the difference between "has
skills" and "learns better" — the stated objective.

**Needed experiment (designed, not yet run):** matched acquisition curves.
- Arm A: accepted student (`output/character-cvc-assembly-v1/seed-42/step-00000720.pt`,
  `cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`;
  verify `output/academy/ledger/accepted.json` + `accepted()`; current `accepted_development`,
  not historical `98cec6c3…`), train on a novel target skill with a
  fixed data set and step schedule; record accuracy at intervals.
- Arm B: fresh foundation-initialized student, identical target data, seed,
  steps and hardware; record the same curve.
- Compare steps-to-95%. If A reaches mastery earlier, prior curriculum caused
  acquisition acceleration. Report prior teaching cost **separately** so the
  claim is narrow and honest (as the contract insists).
- This is a diagnostic experiment: neither arm is promoted, so the accepted
  lineage is untouched.

## 2. Relearning speed (§131)

The contract asks for *"time/examples to relearn a weakened skill compared with
its initial acquisition."* We measured that patient-role went 0% → 100%, but
not whether relearning was cheaper than the original lesson. Add this to the
rehearsal-selector validation.

## 3. Cost accounting (§142)

Report total and marginal training examples, optimizer steps, elapsed time and
replay cost, labeled separately. Current result docs report accuracy and
retention but not cost. Add a cost block to future learning reports. Note the
contract's caution: reduced steps-to-target is not reduced total cost.

## 4. Variation is the defining strategy, not a tactic (§64–77)

The minimal pairs I treated as a clever fix are an instance of the contract's
core method: *"teach the operation through varied operands, positions and
lengths... to induce an abstract, reusable operation rather than a lookup
table."* The frequency-crossed role experiment is the first attempt at this for
the stubborn role gap. Future lesson designs should start from "what should
vary and what must stay constant" rather than "how much data".

## 5. Scaffolding and fading (§113–125)

Worked examples → guided practice → independent practice → diagnostic feedback
→ transfer. My lessons jump straight to independent practice. A tractable first
step: include partial-answer frames in TRAIN rows (e.g. `Who chased the mat?
The ___`) and fade them, then verify on full independent exam prompts. This is
a data-design change, not an architecture change.

## 6. Teacher infrastructure (TEACHER_CONTRACT §§69–85)

A deterministic local teacher pipeline already exists (`src/mentra/teachers/`)
and is the contractually correct home for evidence-led instructional decisions.
My adaptive selection lives in bespoke scripts. The uncertainty-guided lesson
selection should eventually be expressed as a teacher decision (choose concept,
choose strategy, request verified micro-update) rather than a script flag.

## 7. Sealed exam separation (§136)

My exams are regenerated from the same generator designs with different seeds.
The contract requires genuinely sealed, generator-seed-independent confirmation.
Future lessons should freeze exam rows to immutable files with recorded hashes,
not regenerate them from shared code.

## Priority order

1. Positive-transfer measurement (the objective's core claim).
2. Frequency-crossed role experiment (already running) — tests variation on the
   last generalization gap.
3. Relearning-speed and cost blocks in reports.
4. Scaffolded/faded TRAIN rows in one lesson as a controlled comparison.
5. Express adaptive selection through the teacher pipeline.

No architecture change, model scaling, image pathway or reserved module is
implied by any of these — all are curriculum/data/measurement changes.
