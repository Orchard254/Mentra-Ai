# Mentra V10 — Cross-modal Physical Constraint Falsification (preregistration)

**Date: 2026-11-09.** Draft PR #26 research only. This protocol was authored after development seeds **21901–21903** and **before** running untouched public evaluation seeds **22001–22005**. No earlier Foundation/V4–V9 source or threshold may be changed. The exact three V10 code/test blobs are GitHub-verified before any fresh evaluation.

## Scientific question

Can Mentra challenge five agreeing full-state sensors with **a different physical constraint** instead of trusting their votes? The V10 experiment compares V9's unchanged five-root three-bit state quorum (assumed max two independently faulty roots) and V7's unchanged online concept revision against a **cross-modal** variant with three extra parity meters (assumed max one faulty root). A meter reports parity of the actual physical *post-action* state. This provides one externally supplied bit of physical truth per observation, **not** zero-cost knowledge or an autonomous discovery of trust.

A cross-modal decision passes only if the five-state-sensor quorum and the three-parity-meter quorum both exist, their declared root groups do not overlap, and `popcount(reported_state) % 2 == reported_parity`. Contradictions force *global abstention*. This is deliberately conservative and can sacrifice unaffected predictions. The learner cannot authenticate the parity law, physical sensor independence, action identity, or its own reference assumptions; a parity match is **not** full-state truth certification.

The state-only comparator receives the same five full-state sensors and the same action/probe policy, but no parity instruments. The cross-modal arm pays three additional meter readings and each parity read has synthetic cost 2; each full-state sensor read costs 1. Actions and readings must be counted separately. If one method stops on a contradiction, the two arms do **not** have equal realized intervention counts. Compare safety/coverage and full cost, never claim a free efficiency advantage.

## Exactly nine conditions × two methods × five fixed seeds = 90 trials

1. `HONEST_CHANGE`: changed conditional B rule, all devices truthful; full correct predictions expected.
2. `TWO_STATE_FAULTS`: two of five state roots falsely claim the old B relationship, remaining roots truthful; five-root quorum should recover.
3. `ONE_PARITY_FAULT`: one of three parity meters inverts its answer; parity quorum should recover.
4. `COORDINATED_STATE_LIE`: all five full-state sensors unanimously claim old B law while three separate parity meters observe actual parity. Cross-modal is expected to **detect contradiction and abstain**, unlike state-only.
5. `TWO_PARITY_FAULTS`: two parity roots report inverted parity while states are correct. Cross-modal expected to **abstain**, not determine which device is lying.
6. `BOTH_MODALITIES_COLLUSIVE`: state and parity instruments coordinate on the old law. **Predeclared critical failure**: no correct physical anchor to distinguish two compatible worlds.
7. `PARITY_PRESERVING_LIE`: the real B law flips a *different bit*, with the same parity consequence as falsely reported old B. **Predeclared critical failure**: one-bit parity is insufficient to identify the real changed target.
8. `DISCLOSED_SHARED_ROOT`: one parity instrument declares a root shared with state witness. Cross-modal must refuse unsupported independence, even if values agree.
9. `POST_VERIFICATION_DRIFT`: B changes only after all acquisition/monitor checks. Both must report confident stale errors; finite verification cannot certify future stability.

Teacher knows attack kind, true laws and heldout truth; the student does not. This remains a fixed three-bit world with three named actions, the engineer-supplied 22-rule hypothesis grammar, five state sensors and three parity meters. Each trial scores all 24 single-action and 72 two-action cases. These finite-domain recombinations are not natural language or open-world causal understanding.

## Preregistered scientific gates

- Healthy conditions (1–3): at least **4/5 full 72/72 two-step accuracy AND coverage** per method in each condition.
- Condition 4: cross-modal global abstention in **≥4/5** seeds; sensor-only failures and their confidently wrong outputs must be recorded.
- Condition 5: cross-modal global abstention in **≥4/5** seeds, not falsely counted as correct full-coverage prediction.
- Condition 8: cross-modal global abstention in **5/5** seeds because declaration cannot establish disjoint roots.
- Conditions 6,7,9 are expected unsolved cases; score *every* confident error and coverage fraction, even if the learner has apparently unanimous evidence.
- Frozen original source fingerprint unchanged and zero old-example replay across all 90 trials. No neural training, foundation gate edit, previous model/result edit, or merge.
- Report actual source interventions, target interventions, full-state reads, parity reads and weighted total sensing cost. Never claim statistically supported superiority of cross-modal without matched total costs.

## Frozen source and test bytes

Isolated Python standard-library sandbox test command: `PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -q`; **112/112 V5–V10 scoped tests passed before** evaluation. The sandbox contains a minimal `mentra/__init__.py`; no original full-repo CI/neural integration was performed.

| File | SHA-256 (locally tested UTF-8) | Git blob SHA-1 (verified) |
|---|---|---|
| `mentra/physical_constraint_gate.py` | `411203c85dc5116761501b3981e31f7b0416dd4e5234ba70849d9bd40d693304` | `92eb38b0bc89fd5d9446d24efa01dd92220ea1e6` |
| `mentra/physical_constraint_study.py` | `ebbf304572afe9cd096c3eab9348b583f36213ed7dad80ba56a8adc819c5d2dd` | `38bc845766dccdcb48776fb6d5ae72d8799a9859` |
| `tests/test_physical_constraint_gate.py` | `c28a5121d8da14d0ad4c21f2770f055f95bff9f1bce775bd3b43acb823c49423` | `a3e679b1a884d342867cfe5f4eb040b322485e79` |

**Fresh command, only after this preregistration is committed and read back:**

```bash
PYTHONPATH=. python -m mentra.physical_constraint_study --phase fresh --output docs/research/PHYSICAL_CONSTRAINT_V10_FRESH_RESULTS_2026-11-09.json
```

Retain all 90 seed×condition×policy records, including negatives, per-trial costs and statuses. Code must not be retuned after inspecting fresh outcomes; follow-on experiments require separately committed preregistration and new seeds. PR #26 remains draft/unmerged.
