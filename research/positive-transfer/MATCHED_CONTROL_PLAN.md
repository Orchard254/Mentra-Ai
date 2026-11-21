# Format-matched positive transfer — pre-registered, not started

## Why the first transfer test was inconclusive

`scripts/positive_transfer_test.py` compared the accepted student (Arm A) to a
fresh foundation model (Arm B). Arm B cannot produce the answer format
(`????...`), so beating it is necessary but not sufficient for positive transfer.
Curve preview confirmed arm A also fails: held-out target accuracy *decreases*
0.248 → 0.019 over 2000 steps, because training on a fixed answer vocabulary
suppresses never-reinforced held-out nouns. So the first test measured the
novel-vocabulary weakness, not transfer. It is preserved as a negative result.

## Rigorous design — hold format competence constant

Two checkpoints that are both cue-free format-competent but differ in the
relevant prior skill (verified read-only):

| Arm | Checkpoint | Role binding | Cue-free format |
|---|---|---|---|
| A (prior) | accepted `98cec6c3…` | yes (`The cat.`) | yes |
| B (control) | `V2/KICD/surface-form/cue-free` `b9205039…` | no (`Student: s`) | yes (`Hello mother, the cat is good.`) |

Both can emit the target answer format; only A has the role-binding prior. If A
acquires a **new role-like operation on known nouns** faster than B, the
difference is attributable to the prior skill, not to basic format competence.

## Target skill (new operation, known nouns)

Use a role frame with a **new verb** not in the accepted student's taught set
(e.g. `carried`/`pushed`), with nouns drawn from the shared taught vocabulary so
the answer tokens are already in both students' emit repertoire. Passage
`The {A} {verb} the {B}. Who {verb} the {B}?` → `The {A}.` Train/dev split by
noun combination (disjoint), same frame. This isolates "learn a new relational
frame" while removing the novel-token-composition confound.

## Gates (fixed before any run)

| Check | Bar |
|---|---:|
| New-verb role exam, held-out noun combinations | ≥ 95% for Arm A |
| Steps-to-95 Arm A < Arm B | required for positive transfer |
| Both arms: termination 1.0 | required |
| Accepted student protected; neither arm promoted | required |

## Residual confound (must be reported)

Arm B is from an earlier lineage with less total training, not a matched-cost
control. A win for A could partly reflect greater total learning, not just the
role prior. The contract (§74, §142) requires matched total costs for a strong
claim. This design therefore establishes a *necessary* condition (format-matched
transfer) and must be labelled as suggestive, not conclusive. A fully rigorous
test needs retraining a matched-cost control — deferred, since it is a large CPU
job with no accepted-student benefit.

## Decision rule

- If A reaches 95% and B does not (or A much earlier): suggestive positive
  transfer; record with the cost caveat. Do not claim a breakthrough.
- If both or neither reach 95%: no transfer signal; record negative.
- In all cases preserve the first test's negative result and the curve data.

## Status

Matched control **DESIGN INVALIDATED before running** (2026-11-21). Read-only
probe of the proposed control `V2/KICD/surface-form/cue-free` shows it emits
`Student: f` for the role target format, not `The {noun}.` — it is NOT
format-competent for the target. The plan's premise (SMS cue-free format
competence transfers to the role answer format) was wrong. Running it would have
reproduced the same format confound as the fresh-scratch arm. Do NOT run as
designed. A valid control needs a checkpoint that can emit `The {noun}.` but
lacks the specific prior under test — no such checkpoint exists in the linear
lineage (format competence and role skill co-occur). Rigorous transfer therefore
needs a matched-cost control trained separately, which is out of scope here.
Preserved as a design failure. The FIRST (fresh-scratch) test result is below.

## First test result (2026-11-21) — negative

`output/positive-transfer/result.json`: `positive_transfer = False`,
`steps_saved = None`. Arm A (accepted student) accuracy 0.248 → 0.019 over 2000
steps (monotonic decrease); arm B (fresh) 0.000 throughout; neither reached 95%.
Zero-shot target baseline was 0.133. Elapsed A 789s, B 970s.

**Interpretation:** this test conflated transfer with the known novel-vocabulary
weakness (answer nouns were held-out whole words never seen in target TRAIN).
Training on a fixed answer vocabulary strengthened the role→trained-noun mapping
and actively suppressed the never-reinforced held-out nouns. It is a **negative
result for transfer as designed**, and a direct demonstration of the prior
mechanism. It does NOT show that prior learning is absent — it shows the test
paradigm cannot measure it. The format-matched control above is the corrected
design; it remains to be run. Both curves and the negative verdict are preserved.
