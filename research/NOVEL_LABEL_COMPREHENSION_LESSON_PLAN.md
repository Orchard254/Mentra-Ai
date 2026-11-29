# Preregistered bounded lesson — one-hop novel-label comprehension (2026-11-29)

**Status:** design only. No training run is authorized by this document.

## Evidence and hypothesis

`NOVEL_LABEL_BOTTLENECK_RESULT.md`: trained forced choice 1.000, novel forced choice 0.5556 vs
shuffle 0.4444, novel emission 0.000. The student can answer with trained `yes`/`no` tokens but
barely accepts a true novel label; emission is a separate, architecture-level boundary.

Hypothesis: teaching the **one-hop novel label→group relation** in the diagnostic's own format will
raise novel-label comprehension while preserving prior skills. This is a prerequisite step, not a
repeat of the failed three-hop novel-label composition lesson: the earlier lesson required chaining
novel labels across three facts; this one teaches the single relation the diagnostic measured.

## Training policy from measured accelerators

- Parent: accepted `c91a3c2d…`, unchanged tokenizer/architecture.
- Prerequisite gate: parent must score ≥0.95 on category, two-hop and three-hop prior exams.
- Recipe: balanced yes/no minimal pairs with identical passage and only the queried group changed;
  same-family hard negatives; cover-balanced trained phrasings; 3,000 hold-back rows; full rehearsal
  of all accepted skills; broken-chain pairs; vocabulary-isolation assertion.
- Novel labels: fixed training seed 99001; held exam vocabulary from seed 424242 (disjoint strings);
  unseen subject names and unseen phrasings.
- Three seeds (27182, 314159, 271831), 900 steps, identical locked optimizer; random-label control
  arm with the same data and steps.
- Loss: ordinary answer-masked CE only. No new parameters, no margin tuning, no architecture change.

## Fixed gates (unchanged bars)

Per seed: held novel-label comprehension ≥0.90; yes recall ≥0.95; no recall ≥0.95; all nine prior
skills ≥0.95; parent letter-loss increase ≤+0.40. Line gate: correct arm beats random-label control
on ≥2/3 paired seeds and has higher mean held accuracy. Promotion requires all three seeds, the line
gate and a canonical decision with gates re-verified. No gate widening, no retry with tuned steps,
no promotion from a partial pass. `c91a3c2d…` frozen on any failure.

## Stop condition

If any seed shows the old memorization signature (trained pairs high, held pairs answered "no"),
record it and stop. Do not convert evaluation failures into teaching data.

## Revised bounded lesson — preregistered 2026-11-29, NOT executed

The executed lesson failed 0/3 with correct mean held 0.7074 below control 0.7241
(`NOVEL_LABEL_COMPREHENSION_LESSON_RESULT.md`). Two measured bottlenecks, not the held score itself,
drive the revision:

1. **Retention regression:** `threehop_broken` fell to 0.6375 and 0.9250 on two correct seeds.
2. **Unstable answer balance:** yes-recall ranged 0.5222–0.9833 and no-recall 0.3611–0.8611.

Fixed revisions, declared before any rerun:

- Extra rehearsal of the broken-chain skill: target **4,000** rows total. Feasibility check before
  execution showed the generator yields 600 unique rows per seed and 1,322 across five seeds, so
  the cap is unattainable with the existing generator. Amended before running: add **all available
  unique extra rows** from seeds `seed+1…seed+5`, deduplicated against the base recipe, and record
  the exact achieved count. No new generator or architecture is introduced.
- Class-balanced loss weighting: `yes` answer rows weighted **2.0**, `no` rows weighted **1.0**,
  applied to answer-masked CE only. Weights are fixed now; no post-result tuning.
- Everything else unchanged: same parent, tokenizer, architecture, 3 seeds, 900 steps, exam
  vocabulary, matched random-label control, and all gates (held ≥0.90, yes/no ≥0.95, all prior
  ≥0.95, letter Δ ≤+0.40, correct beats control ≥2/3).

**Stop rule:** if the control arm again matches or exceeds the correct arm on held accuracy, or any
prior skill regresses below 0.95, this comprehension line closes. No promotion, no gate widening,
no architecture change; `c91a3c2d…` stays frozen. This document authorizes design only — a training
run requires a separate explicit decision.
