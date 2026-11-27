# Subject-to-chain binding investigation — evidence summary and decision points (2026-11-27)

Accepted student throughout: `c91a3c2d…` (checkpoint SHA verified each turn). No promotion occurred.

## What has actually been measured

| Line | Record | Result |
|---|---|---|
| Data-only binding lesson | `SUBJECT_BINDING_RESULT.md` | 0.5042 binding, chance across conditions; failed |
| Frozen-base binding readout | `BINDING_READOUT_RESULT.md` | train 0.495, held 0.4917; linear probe 0.604 train / 0.483 held; failed |
| Subject tether | `SUBJECT_TETHER_RESULT.md` | 0.4375 vs untethered 0.5125; failed |
| Auxiliary masked-retrieval objective (3 seeds × 2 arms) | `AUXILIARY_BINDING_RESULT.md` | correct 0/3, mean held 0.4375 vs random-label control 0.4896, 0/3 wins; `threehop_broken` 0.575–0.850; failed |
| Capacity diagnostic | `BINDING_CAPACITY_RESULT.md` | 16 fixed rows fit 0.500, fresh 0.500 after 1200 steps; capacity/learning-rule gap |
| Internal representation probes | `BINDING_PROBE_RESULT.md`, `HELD_LABEL_AVAILABILITY_PROBE_RESULT.md` | subject identity 1.000 decodable; binding at/below shuffle with healthy controls; equality code label-specific |
| Authorized intervention map | `BINDING_PATHWAY_SCAN_RESULT.md` | only final prompt token transfers answers (L1 0.2333, L2/L3 1.0, controls 0.000); all passage roles and query subject 0 transfers |
| Controlled same-query redesign | `BINDING_CONTROLLED_SCAN_PLAN.md` | closed before execution: no receipt-verified same-query/opposite-answer pair with fully trained chains and aligned spans |

## What is established

- The accepted student can learn closed-set relational lessons (three-hop/two-hop/category all 1.000 on sealed unseen entities in their accepted records).
- Subject identity is decodable from hidden states in a failed research checkpoint; the accepted checkpoint's internal binding code has not been directly established.
- Answer-relevant information is causally available at the final prompt position, and patching there can transfer answer polarity.
- No training intervention tried so far created subject-to-chain binding under the preregistered gates.

## What is NOT established

- Whether the accepted student forms a subject-indexed chain relation internally.
- Whether a zero result at passage positions reflects absent information or an inaccessible/distributed code.
- Any new learning capability from the auxiliary objective or the intervention map.

## Constraint that blocks another activation-swap experiment

Verified from the accepted checkpoint's training receipts: 900 `yes` rows query `animal`; no `no` row queries `animal` (only `plant`/`artifact`). A same-query/opposite-answer pair therefore cannot be built from trained examples. Counterfactual chain facts would make passage-role results uninterpretable, so that line is closed.

## Decision points for the owner (no experiment has been started)

1. **Read-only diagnostic on semantically valid trained examples** — e.g. a properly controlled correlational probe on the accepted checkpoint using trained category/superfamily items, string-disjoint controls and a working identity positive control. Would need its own preregistration; it cannot reuse the closed activation-swap design.
2. **New bounded learning hypothesis** — a training-policy change aimed at subject-indexed binding, preregistered with held-out exams, prior retention and a frozen accepted student. Requires owner authorization for the CPU run.
3. **Close the binding line** and redirect to a different capability (e.g. uncertainty-guided selection or context-fact integration) with its own preregistration.

Until one is chosen, no further instrument redesign or training run is justified. All existing negative records are preserved as evidence.
