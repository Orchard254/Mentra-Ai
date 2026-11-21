# Novel-token role experiments — outcomes (2026-11-21)

All four candidates trained from the accepted parent `98cec6c3…`, same 3500-step
budget, frozen tokenizer, foundation profile, full rehearsal, fixed ≥95% gates.
**All four were rejected; the accepted student is unchanged.** Negative evidence
preserved.

| Arm | role_novel | Mechanism change | Retention | Verdict |
|---|---:|---|---:|---|
| frequency-crossed | 0.633 | common patient, cross freq | +0.15 | rejected |
| novel-token roles | 0.850 | composed nouns, held-out combos | +0.201 | rejected |
| + syllable contrast | 0.862 | same-first-syllable minimal pairs | +0.34 | rejected |
| wide syllables | 0.879 | 2775 vs 1225 distinct operands, 3000 pairs | +0.249 | rejected |

All guards ≥95% except the wide arm's construction 93.3%. Termination 1.0.

## What was established

1. **Composition ability exists** in the accepted student (K1 blend probes:
   ma+ma→mama, ba+ko→bako, so+ni→soni correct, 3/4). So the role pathway simply
   does not reliably route agent identity through the composition operation.
2. **Data design moved the capability substantially**: 15% (baseline) → 63% →
   85% → 88%. The information and much of the operation are now reachable.
3. **Error analysis**: residual errors are compositional near-misses —
   `moso→mono`, `kiti→kake`, `bipe→bire`, `baku→bakeru`. The first syllable is
   preserved in ~58% of errors; the second is pulled toward frequent syllables.
4. **Three variants of the same lever** (syllable-level minimal pair, wider operand
   inventory, more pairs) produced diminishing returns (85→86→88%) and consumed
   retention headroom. The data-variation hypothesis is **not sufficient** to
   reach 95%.

## Interpretation

The correct information is present and the role→composition pathway is now
largely trained, but the model has a **precision ceiling on emitting arbitrary
unseen multi-token sequences** in role context — it copies the agent noun from
the passage with ~85–88% fidelity and substitutes a frequent syllable on the rest.
This mirrors the model's K1 blend accuracy (~75–100% on unseen pairs). It is a
capacity/precision limit of the small 4-layer tokenizer-bound student, not a
coverage problem and not destructive forgetting.

## Decision

Stop data-only attempts on this gap. Pushing past ~88% would require a mechanism
change to the read/copy pathway (e.g. a targeted copy/readout mechanism) — a
training-policy/architecture change requiring owner authorization. Per the
adjudication, no such change is self-authorizable, and the retention tolerance
must not be widened. The accepted student and its lineage are protected; all four
negative candidates and their numbers are preserved as evidence.

The positive-transfer test (separately) was also negative as designed; see
`research/positive-transfer/MATCHED_CONTROL_PLAN.md`.
