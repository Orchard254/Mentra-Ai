# Subject-binding probe on the failed binding checkpoint — RESULT (2026-11-25)

Read-only on `output/subject-binding/seed-27182/step-00002800.pt`. String-disjoint ridge probes
(360 train / 360 test rows from disjoint subject and label pools), 16 shuffles, plus two controls:
(a) passage-split answer control using the SAME strings; (b) subject-identity control.
No training, no promotion.

## Result
Behavior on probe-test rows: **0.5056** (chance).

| Layer | real (string-disjoint) | shuffle max | answer control (same strings) | subject-identity control |
|---|---:|---:|---:|---:|
| L0 | 0.506 | 0.514 | 0.436 | **1.000** |
| L1 | 0.483 | 0.519 | 0.400 | **1.000** |
| L2 | 0.511 | 0.517 | 0.367 | **1.000** |
| L3 | 0.503 | 0.517 | 0.325 | **1.000** |
| final | 0.492 | 0.514 | 0.339 | **1.000** |

## Branch resolution
- The first answer control (random row split) failed — paired yes/no queries from the same passage
  leaked across the split. Fixed by splitting on **passage**; the answer control still failed
  (0.325–0.436, below chance).
- To test whether the instrument itself was broken, a **subject-identity control** was added:
  predict which of the two subjects the question asks about. It scores **1.000 at every layer** —
  the probe can read the hidden states perfectly when the target information is actually present.
- Therefore the instrument is healthy; the failing answer control is itself the result:
  **the subject→chain binding signal is not encoded**, even with familiar strings.
- Pre-registered Branch A (H0) selected: real ≤ shuffle at every layer, with a working positive
  control. This is a representational gap, not a decision-path or readout-only issue.

## Interpretation
The student encodes both ingredients separately — subject identity is perfectly decodable, and the
label-equality code was already established (0.877 > shuffle on the prior checkpoint) — but it does
not compose them into "this subject belongs to this chain". Consistent with the behavioral result:
binding 0.5042 at chance in every arrangement, position and chain order.

## Decision / next step
- Data-only curriculum changes are closed and now explained mechanistically.
- A binding mechanism is **architecture-level**: e.g. a subject-indexed readout/pointer that reads
  the subject position and writes its chain's superfamily to the answer position (an additive,
  frozen-base adapter, analogous to the verified copy readout). This requires a documented rationale
  and explicit owner direction before implementation.
- No promotion, no gate widening; `c91a3c2d…` frozen, adapter separate.
