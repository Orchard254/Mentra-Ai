# Corrected representation probe — relation code detected (2026-11-28)

Preregistration and Amendment 1: [`REPRESENTATION_PROBE_PLAN.md`](REPRESENTATION_PROBE_PLAN.md).
Historical raw output: [`REPRESENTATION_PROBE_EVAL_RESULTS_V2.json`](REPRESENTATION_PROBE_EVAL_RESULTS_V2.json).
Corrected rerun: [`REPRESENTATION_PROBE_EVAL_RESULTS_V3.json`](REPRESENTATION_PROBE_EVAL_RESULTS_V3.json).
**The V2 per-class figures listed below are precision, not recall**, and are preserved only as the
original record; V3 supersedes them with correctly computed recall and full provenance.
Frozen accepted `c91a3c2d…`; no training, promotion, architecture or threshold change.
The first invalid run is preserved in `REPRESENTATION_PROBE_RESULT.md`.

## What changed from the invalid run

Capture is at the queried subject's **second occurrence**, after the passage has been processed;
yes/no category pairs are deduplicated by passage; superfamily classes are balanced. The chance
baseline is the held-out majority share `0.3874`.

## Measured result

546 receipt-verified unique passages, 24 train / 6 held-out subjects, 435 / 111 rows.

| Layer | Relation (held-out subjects) | Shuffle | Identity | V2 per-class (PRECISION, historical) | V3 per-class RECALL (corrected) |
|---|---:|---:|---:|---|---|
| L0 | 0.3243 | 0.3243 | 0.8755 | 0.162 / 0.417 / 0.400 | 0.214 / 0.233 / 0.500 |
| L1 | 0.5856 | 0.2613 | 0.9670 | 0.436 / 0.700 / 0.750 | 0.857 / 0.326 / 0.675 |
| L2 | 0.6306 | 0.2973 | 0.9231 | 0.576 / 0.895 / 0.576 | 0.679 / 0.395 / 0.850 |
| L3 | **0.6667** | 0.3604 | 0.9634 | 0.692 / 0.743 / 0.600 | 0.643 / 0.605 / 0.750 |

Positive control passed at L1–L3 (identity 0.9231–0.9670 ≥ 0.90); shuffle stayed within the gate
(≤0.40 and ≤ baseline+0.05) at every layer. Best layer L3: margin `0.6667 − 0.3874 = 0.2793`
over the preregistered baseline. The V3 rerun reproduced identical accuracies and verdict with the
corrected recall; it also archived the checkpoint file SHA `9595fb7f…`, probe source SHA
`9743a07d…` and data source.

**Verdict: `RELATION_CODE_DETECTED`** (unchanged by the evidence correction).

## Interpretation — deliberately narrow

At the queried subject's position, blocks L1–L3 carry a superfamily code that a fixed ridge probe
can read for subjects never used in probe training, well above balanced chance and shuffled-label
controls. This is **linear decodability of a subject-to-superfamily relation in the accepted
student's hidden states**, not proof of a dedicated circuit, and not proof that ordinary inference
uses this information to answer. Earlier behavioral and intervention results (failed binding
lessons, no passage-role activation transfer) remain unchanged.

This is the first positive internal-representation result on the accepted checkpoint; it does not
constitute a new learning capability, a promotion, or a change to any acceptance gate. As recorded in
the preregistration, the stimulus type changed from the original three-hop framing to single-fact
category rows before execution; the result therefore concerns category-context information at a
query-side subject position for unseen nonce subjects, **not** a three-hop chain computation or a
subject-specific binding circuit. The archived per-class figures were computed as precision by the
earlier helper and are superseded by the corrected recall implementation; headline accuracy and the
verdict are unaffected.

## Integrity

- Checkpoint file SHA and accepted weights `c91a3c2d…` verified; frozen throughout.
- Full suite 388 passed; focused tests 7 passed.
- Prompts, subject lists, shuffle permutation and per-class recall recorded in the raw artifact.
- No training, promotion, architecture or threshold change.
