# Mentra V12 — Differential intervention semantics (fresh-seed adjudication)

**2026-11-09. Verdict: BOUNDED_FUNCTIONAL_MASK_REVISION_PASS_WITH_UNRESOLVED_COHERENT_DECEPTION.** This is a finite synthetic three-bit study, not autonomous physical truth discovery, general semantics, neural training or Foundation V1 certification.

## Prospective evidence

The exact learner, teacher-only study, 24 new regression tests and dated protocol were committed in commit 22fa783 and independently Git-blob verified **before** the fresh seeds 26201–26205 were evaluated. Development seeds 26101–26103 were separate. No exclusions, source edits or tuning followed the results. The isolated Python 3.13.5 V5–V12 suite passed **157/157** tests before and after scoring. Original neural repository CI and GitHub Actions were not run.

All nine prespecified scenarios, two intervention policies and five seeds ran: **90/90 trials**. There are 84 relative parity-change opportunities per trial (3 meters × 28 unordered pairs from eight states), or 7,560 across the study. Correctness is among answered predictions; abstentions are separately counted.

| Scenario | One actuator/context: correct / covered | Two actuators × two contexts: correct / covered |
|---|---:|---:|
| Honest constraint physics | 420/420 | 420/420 |
| One incorrect declared parity mask | 420/420 | 420/420 |
| Primary actuator labels swapped | 340/420 (80 wrong) | 280/280 (140 withheld) |
| Sensor context-dependent | 340/420 (80 wrong) | 280/280 (140 withheld) |
| Sensor output polarity inverted | 420/420 | 420/420 |
| Both actuators coherently mislabelled | **340/420 (80 wrong)** | **340/420 (80 wrong)** |
| Coherently spoofed sensor calibration | **340/420 (80 wrong)** | **340/420 (80 wrong)** |
| Both actuators silently fail bit-0 toggle | **260/420 (160 wrong)** | **260/420 (160 wrong)** |
| One constant, non-discriminating meter | 280/280 (140 withheld) | 280/280 (140 withheld) |

All predeclared positive-case feasibility/abstention gates passed on every fresh seed, with no false exclusion of the specified negative controls. Overall: **7,560 opportunities; 7,000 answered; 6,200 correct; 800 confidently wrong; 560 withheld**. The replicated policy prevented 160 wrong answers caused by one misleading actuator or nuisance-context dependence, but **cannot** detect coordinated errors that preserve all four measurements.

## What was learned and what remains unknown

The learner infers a Boolean functional response mask from changes induced by purported bit toggles. If an observed response contradicts the declared mask, it can revise that assumption using no absolute target labels. If different actuator/context checks disagree, it abstains selectively on that meter while retaining the others. Inverted absolute output offsets remain deliberately unidentified because parity *differences* are invariant to them.

This is an **assumption-testing preflight**, not proof that actuator identities, provenance, meter physical independence, parity offset, or underlying physics are truthful. An identical mislabelling of both actuator variants, a non-acting pair of actuators, or a spoofed sensor can fool the learner. Relative and absolute semantics must not be conflated. Each report explicitly sets all authentication properties to false.

## Costs and reproducibility

- Single policy, 45 runs: **405 simulated action activations; 810 sensor-bit reads**.
- Replicated policy, 45 runs: **1,620 simulated actions; 3,240 bit reads**.
- Total: **2,025 actions; 4,050 bit reads**. Replication costs four times as much per run; this is **not** an equal-budget comparison.
- The learner stores only 9 or 36 Boolean difference cells plus bounded metadata/digest, not raw before/after row histories. Fixed three-bit sensors and known commanded bit identities are substantial outside assumptions. No claim of scalable or general learning is warranted.
- Full per-trial source-of-truth JSON (including all 90 trace digests and per-seed costs) has **124,826 UTF-8 bytes**, SHA-256 **2def88039eab570b97fea739faf4bd69b97647bdd1be30c9c76848cd17957db7**. It is committed as the exact zlib-compressed, base64-encoded ASCII file INTERVENTION_SEMANTICS_V12_FRESH_RESULTS_2026-11-09.json.zlib.b64; a deterministic decode must produce that checksum. Re-running the same seeds would be a replay, **not** independent replication.

## Decision

Keep V12 as a bounded demonstration of **falsifying some declared physical sensor assumptions** without a trusted absolute teacher label. Do not connect it to neural Mentra as a certified truth source. Next test authenticated action identity, truly independent intervention mechanisms, new nonlinear/unknown constraints, and unknown latent dimensions under matched physical/compute costs. Keep PR #26 **draft and unmerged**; prior V4–V11 and frozen Foundation V1 outcomes unchanged.
