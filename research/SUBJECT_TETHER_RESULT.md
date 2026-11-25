# Subject-tethered chain lesson — FAILED at fixed gates (2026-11-26)

Pre-registered in `SUBJECT_TETHER_DESIGN.md`; additive `--tether` mode (`a54e3c79`), seed 27182,
2800 steps. Research arm, no promotion, `c91a3c2d…` frozen.

## Result
| Gate | Value | Verdict |
|---|---:|:---:|
| sealed ≥0.95 + per-class | 0.6646 | FAIL |
| held ≥0.90 (unseen subjects/labels/phrasings) | 0.4000 | FAIL |
| held-same-form ≥0.90 | 0.5844 | FAIL |
| broken ≥0.90 | 0.4958 | FAIL |
| binding ≥0.90 | 0.4375 (yes 0.0-ish / no-biased) | FAIL |
| sanity ≥0.95 | 0.4844 | FAIL |
| termination | binding 0.988 (others 1.0) | FAIL |
| prior retention ≥0.95 | two-hop 1.000, category 0.9938, others 1.000 | PASS |

## Mechanism control (the decisive comparison)
- **Tethered** binding exam: 0.4375
- **Untethered** control on the SAME held strings and question format: 0.5125

The tether did not improve binding at all — if anything slightly worse. Explicitly repeating the
subject in every chain step does not teach subject-to-chain binding. The idea is falsified.

## Interpretation
The format change was applied correctly (preflight passed; sampled tethered rows show
`x is a young y. x's y is a z. x's z is in the s group.`). The student still answers from a global
yes/no prior on two-chain passages. This is consistent with the earlier evidence: subject identity
is decodable (1.000) but the binding signal is absent even on familiar strings, and a frozen readout
over those states could not learn it. Three distinct interventions — more data, a readout, and a
tethered format — now fail for the same reason.

## Decision
- No gate widened; no promotion; `c91a3c2d…` frozen. One decisive failure stops this line.
- General knowledge-driven QA, composition and subject binding remain unestablished. The honest
  position is that the current architecture/training policy does not acquire this capability with
  any intervention tried so far. Further work needs a genuinely different learning principle,
  pre-registered before any run; do not iterate minor format variants.
