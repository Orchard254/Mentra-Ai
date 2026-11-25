# Broken-chain failure is a generator confound, not a missing capability (2026-11-25)

Read-only diagnosis of the failed complete-recipe checkpoint `a7846048…`.
No training, no promotion. This refines `COMPLETE_RECIPE_RESULT.md` and the inconclusive
`FALLBACK_PROBE_RESULT.md`.

## Evidence
Sampling 12 broken-chain rows from the failed checkpoint:
- 6 rows query the **true** superfamily → model answered `no.` on all 6.
- 6 rows query the **distractor** superfamily → model answered `yes.` on all 6.
- Sample accuracy **0/12** — a systematic inversion, not noise.

Inspecting `build_fresh_broken_pairs()` shows the cause in **my generator**:
```
passage = f'{a} is a young {b1}. The {b1} is a {c1}. {true_fact} But {distractor}'
```
The true chain's superfamily is **always stated first**, the distractor's **always last**. A
model that answers "yes iff the queried group is the last one mentioned" gets every row wrong in
exactly the observed pattern (first-query → no, last-query → yes). The exam therefore measured
**recency**, not subject/chain tracking.

## Why this matters
- The 0.2896 broken score is not evidence that the student cannot track chains; the test could not
  distinguish tracking from recency because the correct answer was anti-correlated with position.
- This is the same class of bug as earlier harness faults (ID collisions, unused `form` variable):
  a structural confound in generated data, found by reading actual rows and model answers.
- It does **not** retroactively validate the run's other gates: sealed 0.8771 and held 0.8875 still
  failed, and the fallback probe remains mixed/inconclusive. No gate is widened and nothing is
  promoted.

## Consequence (pre-register before any run)
The broken-chain test must **counterbalance order**: in half the rows put the true chain's fact
first and the distractor second; in the other half reverse them. Then recency cannot solve the exam,
and a correct answer requires tracking which chain the subject belongs to. Add a preflight assertion
that both orders occur with equal counts and that yes/no labels remain balanced. Any run of this
corrected design needs owner approval (multi-hour CPU) and the unchanged fixed gates.

## Corrected generator, statically verified (2026-11-25)
`build_fresh_broken_pairs()` now counterbalances fact order (`order = i % 2`): half the rows state
the true chain first and the distractor second, half reverse them. `preflight_complete` asserts
both orders occur and are balanced within 10%, alongside the existing identical-passage and
template checks. Static run: `PREFLIGHT OK with counterbalanced broken pairs`, order0 = 1200,
order1 = 1200. No training run started for this corrected design.

## Decision
Record the confound; do not reinterpret the failed run as a pass. The corrected generator needs
owner approval before the multi-hour run; unchanged fixed gates apply. Architecture changes still
require owner direction. `c91a3c2d…` frozen.
