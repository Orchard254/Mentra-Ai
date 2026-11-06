# Foundation V1 a1 — Cross-skill ambiguity preflight, 2026-11-06

**State:** local deterministic enumeration **PASS for scored-prefix consistency**; complete GitHub Actions execution **BLOCKED**. No model created, no optimizer, no baseline. The repo source is `mentra/foundation_a1_ambiguity_preflight.py`; a functionally equivalent pure-stdlib local diagnostic generated the counts below. The committed script itself was not executed on a GitHub-hosted runner.

## Scope, enumeration and proof
All **45 unordered skill pairs** were audited for **every jointly scored payload-prefix length** L from `max(min_prefix_A,min_prefix_B)` through **62**. Enumerate every ordered distinct start of the rule with larger initial arity (12P2 through 12P6), i.e. **6,840,900 pair-level generated starts** (not distinct across pairs). The secondary rule must accept the initial tuple (its required first symbols are distinct); extend both deterministic laws until their *first disagreement*. Every length before disagreement is a common prefix with matching next targets; at the disagreement, there is an ambiguous prefix if L is jointly scored. After that, no longer prefix can be jointly consistent. This monotonicity proves the check covers **all eligible starts and scored lengths** without generating millions of redundant long traces.

**Observed: 1,752 jointly compatible scored prefixes; 0 contradictory next-target predictions; 0 identical complete inputs between distinct skills due to distinct cue bytes.** No prefix was removed; cue is present in all ten existing generator definitions and the evidence must be labeled `CUE_SUPPORTED_WEAKER_EVIDENCE`. There is **no demonstrated retention-impossible-by-construction condition at jointly scored positions**. This does *not* establish model capacity or real retention, nor resolve unscored early-prefix ambiguity.

## Per-pair/per-length count summary
40/45 pairs have **zero** compatible jointly scored prefixes and zero contradictions at all eligible L. The five nonzero pairs are:

| Pair | Compatible prefix count | Exact eligible lengths with compatible count | Contradictions |
|---|---:|---|---:|
| S01/S06 | 114 | 2 at each L=6…62 | 0 |
| S01/S08 | 570 | 10 at each L=6…62 | 0 |
| S02/S04 | 114 | 2 at each L=6…62 | 0 |
| S04/S06 | 342 | 6 at each L=6…62 | 0 |
| S08/S09 | 612 | 12 at each L=12…62 | 0 |
| **Total** | **1,752** | all eligible lengths included | **0** |

Every one of the other 40 pairs has `contradictory_by_length[L] = 0`; for the five above, it is also zero at every L. The local machine-readable per-pair/per-length JSON and full 45-line trace are available separately as local reviewer artifacts; the generator in the repository creates the same type of JSON when executed. They are **not** described as CI artifacts.

## Rule and leakage checks
- Periods are 2,3,4,5,6 with first-period distinct symbols. Recurrences use exact `(a+b)%12`, `(a-b)%12`, `(a+2b)%12`, `(2a+b)%12`, `(a+2b+1)%12`; a,b are two previous symbols; initial pair distinct.
- In the old committed deterministic split, all 10 skill-specific train and held-out **unordered starting tuple** sets are disjoint; therefore the *full encoded strings* cannot overlap between train and test under the same cue, because the first tuple is part of the input. This does **not** prove new transitions or prevent an internal pattern from recurring.
- For a1 scientific mastery, the existing split is inadequate: every one of the 12 symbols appears in training for each skill, and unseen combinations of known rules are not generated. Those probe strata are **missing**, so understanding cannot be certified. Fixed-lookback/lookup controls have not been evaluated against all actual mastery rows. The explicit cue makes routing easier. **NO-GO for full a1 understanding gate.**
- The current a1 planning API exposes five mechanisms and fail-closed checks but does not implement approved training for any of them. No old-data samples were rehearsed because no training occurred; the scientific zero-rehearsal claim remains **UNTESTED**.

## Reproducibility / no-training commands used locally

```bash
python /mnt/data/foundation_v1_local/ambiguity_preflight.py > /mnt/data/foundation_v1_local/ambiguity_trace.txt
tail -9 /mnt/data/foundation_v1_local/ambiguity_trace.txt
```

Output closing line:
```text
SUMMARY {"caveat": "Cue makes skill identity explicit and cannot certify uncued rule understanding; unscored early prefixes may be ambiguous.", "date": "2026-11-06", "elapsed_seconds_local_diagnostic": 5.532, "labelled_cue_collisions": 0, "pair_count": 45, "scope": "All admissible ordered distinct start tuples, all 45 pairs, every joint scored prefix length; first-divergence monotonic proof", "scored_prefix_definition": "payload length L after observing L symbols, both skills score next symbol; L in max(min_prefix)..62", "status": "PASS_CUE_SUPPORTED_WEAKER_EVIDENCE", "total_common_scored_prefixes": 1752, "total_contradictory_scored_prefixes": 0}
```

**Important:** This is a pure rule audit, not a runtime test of the full committed harness. The current GitHub Actions job failed before executing steps. See the reviewer summary for job IDs and exact error messages.
