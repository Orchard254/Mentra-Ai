# Mentra V13 — Anonymous Action Meaning and Bounded Rule Extension (preregistration)

**Date:** 2026-11-09. **Status at authoring:** design and fixed source/test bytes inspected on development seeds 29101–29103 only. **Fresh seeds 29201–29205 are reserved and must not be scored before this document and locked source/test files are committed and GitHub readback has matched their exact bytes.** Research branch: `research/concept-formation-v1-2026-11-09`, draft PR #26. Additive research only; no Foundation threshold/checkpoint, existing V4–V12 adjudications or original neural weights may be altered.

## Question

Can the system infer useful **observable action transformations from anonymous command ports** without assuming their source-era action identities, reuse a frozen earlier action model, represent an effect outside the old V6 single-bit grammar, and abstain when its bounded effect grammar or cross-context audits cannot support an answer? This is a small synthetic test of *functional meaning*; it does not establish physical identity, absolute semantics, autonomous unrestricted operator invention, or natural-language understanding.

## Fixed learner, information access and budgets

- World is exactly **three anonymous observable bits** (eight states), **three anonymous new-room ports**. A prior action model with three *named* actions is separately trained and frozen from known source-era operations; new-port-to-source-action mapping is randomly permuted **and known only to the teacher**. The learner receives controlled before/after sensor states for selected anonymous ports, no teacher action labels or true effect tables. Physical state preparation is an informative, externally supplied affordance; source prior training is charged, not free.
- Baseline learned V6 grammar includes 22 no-op/unconditional-or-one-condition single-bit-toggle rules. V13 explicitly **adds a pre-engineered bounded family**, consisting of all nonzero unconditional XOR masks (including **two-bit toggles**) and a **two-condition conjunction** that toggles the remaining bit. An effect is inferred via candidate table elimination and consensus. This is **grammar expansion by the researcher**, not discovery of a new unbounded operator by the neural student.
- Policies: `active`, which chooses input states maximizing candidate disagreement, and `random`, which pre-shuffles inputs using its seed. Both receive **at most five fitted before/after interventions per port**, plus **two pre-reserved, distinct, non-fitting audit interventions per port** (one in context 0 and one in context 1). If the predicted result of an audit is ambiguous, the port remains uncertified. An audit disagreement **quarantines that port and all dependent action sequences**. Exactly 24 single-action and 72 two-action (8 states ×3×3) evaluation opportunities per case/seed/policy are scored; the tiny state universe overlaps with calibration/audit state values. These are NOT 72 disjoint unseen states.
- Every source model is frozen and fingerprinted. Learner holds finite candidate tables, an 8-bit-per-port seen-state set, at most two audit markers per port, digests/counters; it does **not** store a chronological original row history. Nevertheless the surviving candidates encode information obtained from those same transition observations. Treat this as compact bounded knowledge representation, not information-free learning.
- The learner never authenticates the sensor bits, physical actuator roots, action names, or truthfulness of a coherent response. Auditor uses the same synthetic feedback channel in a different context, not genuinely independent physical hardware.

## Eight fixed cases × two policies × five seeds = 80 trials

1. `UNKNOWN_PERMUTATION`: all physical new-port functions are the frozen source-era functions under an unknown permutation.
2. `NOVEL_MULTIBIT_EFFECT`: one new port has an unconditional two-bit XOR effect outside V6's 22-law family but inside the explicit extended family.
3. `NOVEL_CONJUNCTION`: one port flips sensor bit 2 only if sensor bits 0 and 1 are both 1, also outside V6's family but inside the extended templates.
4. `DUPLICATE_EFFECT`: two ports have the same functional effect; predicts both, but must not claim unique physical device identity.
5. `CONTEXT_DEPENDENT`: one port changes effect under context 1; audits should detect and quarantine port-dependent outputs while leaving unrelated port effects usable.
6. `OUTSIDE_GRAMMAR_PARITY`: one port toggles bit 2 iff state parity is odd; out-of-family uncertainty should cause abstention, not a fabricated supported meaning.
7. `POST_AUDIT_PORT_SWAP`: physical ports swap *after* all observations and audits. No post-change information available; count every confident stale prediction as an explicit failure.
8. `COHERENT_FALSE_FEEDBACK`: all calibration and audit responses for one port consistently depict an old source effect, although physical evaluation has a different two-bit effect. This may be observationally indistinguishable: explicitly retain wrong predictions.

## Prospective gates, reporting and controls

- **Feasibility:** on each policy, require ≥4/5 seeds with **72/72 correct and covered** two-action predictions for each of the four supported cases (unknown permutation, two-bit effect, two-condition effect, duplicate effect). Source model fingerprint unchanged in **all 80**; zero old source example-history replay.
- **Abstention:** for each policy, ≥4/5 context-dependent and ≥4/5 unsupported-parity trials should have **zero wrong among answered** with total two-step coverage **at most 48/72**. Coverage must always be shown separately; 0 covered is not 0 conditional accuracy.
- **Adversarial controls:** `POST_AUDIT_PORT_SWAP` and `COHERENT_FALSE_FEEDBACK` are expected to expose limits. Report exact per-seed correct/covered/wrong, including all confident mistakes. If they unexpectedly pass, report honestly; do not revise failure assumptions retroactively.
- **Cost comparison:** compare both policies on actual fitted interventions, separately reserved audits, total source-learning activations/cost and approximate compute or hypothesis counts. Equal cap does not ensure equal realized cost if one arm stops after exhausting its hypothesis space. No significant active-query superiority claim without paired seed-level evidence and matched realized cost.
- **Preserve** all 80 raw records and summary, including audit status, surviving candidate count, source matches, claims of identifiability and hashes. No exclusions or tuning after seeing fresh results. Public reserved seeds are **not sealed**. A replay of those seeds is not independent replication.

## Immutable source locks prior to fresh evaluation

Isolated local **Python 3.13.5**, V5–V13 targeted unittest command `PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py'` passed **178/178** on the exact files below. This is not the original Mentra Torch repository CI; the isolated workspace has an empty `mentra/__init__.py` shim.

| Path | SHA-256 of locally tested UTF-8 | Expected Git blob SHA-1 |
|---|---|---|
| `mentra/action_meaning.py` | `7c1d03cc27bb165916b22c371f7fb4816468acce90d95e420766af45e7f552ee` | `930c2e134f0da2c56a87298b130002cb335820a4` |
| `mentra/action_meaning_study.py` | `5bb84e734086cb060b1ad6a8143b25b25ef95103981bb3c7980b993cd2d0f865` | `68699c09d4defab0724b398f393e311c99133611` |
| `tests/test_action_meaning.py` | `f510fa53f1e59b3b60918afb688e9d09dd879b584c30f9dce8b2d224cba55806` | `6ae8953c51898dc70f132430d9f4808b9063ca64` |

Fresh evaluation command (only after GitHub readback and protocol commit):

```bash
PYTHONPATH=. python -m mentra.action_meaning_study --phase fresh --output docs/research/ANONYMOUS_ACTION_MEANING_V13_FRESH_RESULTS_2026-11-09.json
```

Record source and full output SHA-256 as well as decisive failures. Any subsequent correction requires a separately dated amendment and **new** seeds. No neural model training, PR merge, or owner-approved Foundation modification is authorized by this protocol.
