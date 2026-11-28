# Corrected multi-subject probe — NOT ESTABLISHED (2026-11-28)

Preregistration: [`MULTISUBJECT_PROBE_PLAN.md`](MULTISUBJECT_PROBE_PLAN.md), Amendments 1–4.
Raw output: [`MULTISUBJECT_PROBE_EVAL_RESULTS_V3.json`](MULTISUBJECT_PROBE_EVAL_RESULTS_V3.json).
Immutable run record: `output/multisubject-probe/20261128T175724Z-6995eeeb3f2a/result.json`.
Accepted `c91a3c2d…` remains frozen; checkpoint file SHA `9595fb7f88a79612…`.

## What was tested

Queried-first and queried-second passages were balanced, the capture read the **final** subject
token, the taxonomy used only 8 receipt-verified category→group mappings (`fish`, `insect`,
`reptile` excluded), the layer was selected on a separate set of subjects, and the verdict was
computed on disjoint evaluation subjects. Three predetermined subject splits, four layers and
eight shuffle trials per layer. Chance baseline `0.3333`; required margin `>0.10`.

## Measured result

| Split | Selected layer | Queried | Competing | Shuffle | Identity | Relation control | Cross-position | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 27182 | L3 | 0.4323 | 0.4323 | 0.3207 | 0.9997 | 0.7989 | 0.126 / 0.200 | INCONCLUSIVE |
| 99001 | L2 | 0.4294 | 0.3721 | 0.3230 | 1.0000 | 0.7989 | 0.196 / 0.242 | INCONCLUSIVE |
| 424242 | L3 | 0.3745 | 0.3918 | 0.3198 | 1.0000 | 0.7989 | 0.167 / 0.254 | NO_SUBJECT_INDEXED_CODE |

**Overall verdict: `NOT_ESTABLISHED` (0/3 splits detected).**

## Reading the result

- **Controls worked.** Identity 0.9932–1.000 clears the 0.90 bar; shuffle 0.3207–0.3642 stays
  under the `baseline+0.05` gate at every layer; the queried-first/second positional gate passed
  in all three splits. The earlier first-position confound is no longer the explanation.
- **The effect is absent or too small.** The best-layer margins were `+0.0990`, `+0.0961` and
  `+0.0412` against the required `>+0.10`; two splits were inconclusive and one found no code.
  Subject-clustered intervals all cross the chance baseline.
- **The instrument itself fails its own positive control.** The directly taught
  subject→category relation reached only 0.7989 at the best layers, below the preregistered 0.90
  bar. A readout that cannot recover a known single-fact relation cannot establish a harder
  two-subject relation.
- **No shared, position-independent code.** Training on queried-first and testing on
  queried-second (and vice versa) scored 0.126–0.365 — at or below chance. Per-position decoding
  improved in some layers, but that information did not transfer across orderings.

## Interpretation

This is a genuine negative result for **subject-indexed binding as measured by this instrument**.
It does not prove the student lacks the internal signal in every form; it does show that the
earlier positive findings do not survive position counterbalancing, final-token capture, verified
taxonomy, and independent layer selection. No behavioral binding capability is claimed.

## Integrity

- Verified checkpoint SHA; case manifest and all material dependency hashes recorded; immutable
  timestamped output; 723 receipt-verified facts reduced to 8 verified mappings.
- Focused tests 18 passed; full suite 415 passed before the final timing changes; no hosted CI.
- No training, promotion, threshold change or architecture change. The contrastive pilot remains
  halted because its stated premise is not established.
