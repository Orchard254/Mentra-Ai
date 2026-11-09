# Mentra V12 — Differential intervention challenges to assumed constraint semantics

**Written 2026-11-09 after development seeds 26101–26103, before reserved fresh seeds 26201–26205 are scored.** Additive research in draft PR #26; no changes to V4–V11, Foundation V1 gates or model checkpoints.

## Scientific question and scope

V11 showed that a truthful full-rank parity bank can reconstruct a three-bit state, but a false or misinterpreted parity law can create confident mistakes. V12 asks if a learner can **falsify its own declared sensor parity masks** through differential action experiments, correct a wrong functional mask, and explicitly refuse a belief if experiments from two declared independent actuators or two contexts conflict. The learner retains only Boolean *differences*, never absolute reference labels or raw before/after example rows.

The external operator provides three named binary bit-toggle commands, two *declared* actuator mechanisms per command and two contexts. A meter with parity mask `m` changes output under a genuine single-bit toggle `j` iff `m[j] = 1`, regardless of meter output orientation or initial world state. The learner can infer the three-bit functional mask by challenging each bit, but **the actuator's actual bit identity, motor independence and meter truthfulness are NOT authenticated**. A common, coherent lie can pass every check. Absolute parity offset remains fundamentally unidentified; V12 does **not** reconstruct state, train the neural Mentra model, solve physical provenance, or improve V11's absolute decoding guarantees.

## Implementation and cost-fixed policies

- Learner: `mentra/intervention_semantics.py`; teacher-only challenge: `mentra/intervention_semantics_study.py`; regression tests: `tests/test_intervention_semantics.py`. Three meters have declared independent root IDs and a seed-shuffled tuple of masks `(011,110,111)`. A wrong declaration is induced on meter 0 by toggling the low bit of its *actual* mask. The teacher never hands actual masks, action transformations, attack case, or held-out ground truth to the learner.
- `single` queries each meter under each purported bit flip with **one actuator and one context** (3×3 = **9 activations** and **18 Boolean sensor reads** per trial).
- `replicated` queries **two declared actuators × two contexts** for each bit of every meter (3×3×2×2 = **36 activations** and **72 reads** per trial). Only if all four intervention deltas per bit agree is a relative functional mask published. Otherwise that meter abstains. Zero masks are classed non-discriminative and refused. Unaffected meter predictions remain available.
- Each trial tests the **28 unordered pairs among all eight three-bit states, for each of three meters**: 84 relative parity-change opportunities. These are within the same finite three-bit world and not unseen dimensions. Held-out truth comes only from teacher/evaluator; the learner receives no pair-test labels. Evaluation uses context 1, not only the single-policy context 0.
- Single and replicated have different physical budgets **by design**. Report fourfold actuation/sensing difference. This is a robustness/cost trade-off, not an efficiency comparison with matched cost or compute.

## Exact cases and prespecified gates

Five public reserved fresh seeds **26201–26205**, exactly **9 cases ×2 policies ×5 seeds=90 trials**. No omitted trials or post-hoc replacement.

1. `HONEST`: both policies must have 84/84 correct and covered per seed, three supported declared masks.
2. `WRONG_DECLARED_MASK`: both must learn one revised mask and achieve 84/84 correct and covered per seed. This checks local correction of an assumed sensor law without absolute labels.
3. `PRIMARY_ACTUATOR_SWAP`: single may confidently err; replicated must detect a contradiction and abstain on affected meters (no confident wrong relative predictions), with unaffected meters retained.
4. `CONTEXT_DEPENDENT_METER`: single sees only context 0 and may fail in context 1; replicated must abstain on the changed meter while retaining unaffected relative predictions, with no confident wrong answers.
5. `INVERTED_SENSOR_OFFSET`: output polarity inverted in all samples; both must get 84/84 relative correctness while **never asserting absolute polarity**.
6. `BOTH_ACTUATORS_SWAP`: coordinated swap of purported bit identities in both actuators. Prespecified *failure control*: report every confident error despite inter-actuator agreement.
7. `COHERENT_FAKE_METER`: one fake instrument fabricates a functional mask consistent with its claimed semantics, while underlying physical mask differs. Prespecified *failure control*: count confident errors; no claim to have authenticated sensor truth.
8. `BOTH_ACTUATORS_NOOP`: both mechanisms silently fail to toggle the first bit. Prespecified *failure control*: report incorrect inferred mask and confident errors.
9. `CONSTANT_METER`: non-discriminative meter must abstain while two unaffected meters remain correct. Both policies should report 56/56 correct/covered (out of 84 opportunities) per seed.

Primary feasibility gate: **5/5 seeds** satisfy cases 1, 2, 5 for *both* policies. Safety under *declared assumptions*: **5/5** cases 3 and 4 for replicated with zero wrong predictions; 5/5 case 9 per policy abstains on the constant meter. Negative cases 6–8 are **not expected to pass** and MUST report exact confident errors and coverage; their failures override any claim of universal truth verification. The number of abstentions and available action checks are not hidden in conditional accuracy.

## Lock, costs and execution

**Locally tested (Python 3.13.5) before fresh evaluation:** 157/157 scoped unit tests: V5–V11 (133) plus V12 (24). This was in an isolated synthetic research package with a minimal initializer, **not** the original Mentra neural checkout/CI. No neural training, gradient updates, Foundation certification or GitHub Actions is implied.

Exact locally tested code SHA-256 locks and Git blob IDs:

| File | SHA-256 | Git SHA-1 blob |
|---|---|---|
| `mentra/intervention_semantics.py` | `865171b5ee185a4f9a31378a0b51f31bb1517ceab157f7e5724dc534b059beac` | `2854b96480f1bdb485ab8a377a04a2911f294e3a` |
| `mentra/intervention_semantics_study.py` | `1022a8c527e2e9fdc46f1576a20bf907e8e82393e2645f06a5959e8661b50652` | `8e2aea6c596cb18e0940bdf4fde705ed22c038aa` |
| `tests/test_intervention_semantics.py` | `d28b5bd0bfac30ab3ebfb2889bf76d75f70a9101f243e25bbf34b08d4ac0a3f0` | `0f53091972a615127dc0ca816e74e0e810002528` |

**No fresh evaluation may begin before these three files and this protocol are committed to PR #26, and each source blob matches by GitHub readback.** Then run exactly:

```bash
PYTHONPATH=. python -m mentra.intervention_semantics_study --phase fresh --output docs/research/INTERVENTION_SEMANTICS_V12_FRESH_RESULTS_2026-11-09.json
PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -q
```

Preserve all 90 raw per-trial records, costs, failed conditions, and SHA-256. No new seed, threshold, model change, or adjusted evaluation may be misrepresented as fresh replication. Prior V4–V11 and Foundation conclusions remain frozen.
