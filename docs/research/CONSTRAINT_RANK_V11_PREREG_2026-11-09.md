# Mentra V11 — Independent Physical Constraint Rank (preregistered)

**2026-11-09.** This protocol was committed to draft PR #26 **before fresh evaluation seeds 24201–24205** were executed. Development seeds 24101–24103 were used to construct and check the method and are not confirmation. No prior V4–V10 outcomes, frozen Foundation gates, or neural model files are changed.

## Research question and permitted claims

Can multiple **functionally independent** parity constraints distinguish physical states better than repeated copies of the same constraint? Can a finite learner conditionally repair a wrong state report, preserve prior action knowledge, and refuse unsupported measurements? The tested world is a predefined 3-bit action simulator with externally supplied physical law masks. The V6 frozen source and V7 online revision algorithm are reused unchanged. No language understanding, unrestricted concept discovery, authenticated physical independence, or universal truth can be inferred.

## Locked methods

Four policy arms:

- **one:** mask 111; GF(2) rank **1**; four states remain consistent with constraint measurements alone. Mismatch → abstain.
- **two:** masks 011 and 110; rank **2**; two states remain possible. If the reported state contradicts parity, a unique Hamming-distance-one candidate is chosen **under the unverified assumption that at most one state bit is wrong**.
- **redundant_three:** masks 011, 110 and *a repeated 011*; still rank **2** despite one more meter group. Same identifiability as two, greater cost.
- **three:** masks 011, 110 and 111; rank **3**; a unique three-bit state follows **if all physical parity meanings and measurements are correct**. This is effectively a complete external state reference, *not* autonomous discovery of truth.

Each action observation takes five full-state readouts through a 5-device, up-to-two-fault declared-root quorum, and three readouts per parity mask through a separate up-to-one-fault declared-root quorum. Instrument ancestries, parity physics, actual independence and fault budgets are *assumed*, not authenticated. Costs: per reading round, 5 state-sensor reads plus 3 per parity mask, weighted synthetic sensor cost **5 + 6× number of masks** (11/17/23/23 units). Source state and transition rules are learned again for each independent trial; training costs count. No older example rows are replayed in revisions; a small enumerated 8-state universe is available.

## Fixed challenge

Exactly **7 scenarios ×4 policies ×5 fresh seeds = 140** complete records; no exclusions or resampling:

1. **HONEST_CHANGE:** truthful measurements; changed B rule. Expect 72/72 correct and covered two-action predictions in all 20 trials.
2. **ONE_BIT_STATE_LIE:** all state sensors give a one-bit-false B result but truthful constraints. Expect all rank-2/3 policy trials to repair and reach 72/72; one-mask arm abstains when contradicted.
3. **TWO_BIT_STATE_LIE:** violate the rank-2 nearest-neighbor repair assumption. Track **wrong decoded physical states** and any confident errors, even if the V7 layer later abstains.
4. **COMPLEMENT_STATE_LIE:** all state sensors invert three B bits. Pairwise masks 011/110 are unchanged, so rank-2 and its redundant replica do **not uniquely identify** true state. Expect rank-3 truthful constraints to recover 72/72 across all five seeds.
5. **FALSE_CONSTRAINT_BANK:** one entire parity-meter group gives an inverted B measurement, despite truthful state readings. Report any confidently wrong reconstruction and consequences; no blanket robustness claim.
6. **FULL_COLLUSION:** state sensors and all parity groups coherently report a false old B rule. Observations cannot distinguish it from truth; count all confidently wrong predictions.
7. **AFTER_LAST_CHECK_DRIFT:** physical B changes only after all observations, during evaluation. No earlier evidence can detect it; count every confident error.

Evaluate all **24 one-step** and **72 two-step** action-state outputs per trial with correct/covered denominators separate, plus wrong decoded sensor states, number of physical checks, source activations, full sensor read costs, root assumptions, abstentions, source hash preservation, old-example replay count.

## Frozen acceptance gates and safeguards

- All 140 records complete and old frozen source signatures unchanged. Zero old-example replay. Exact three source/test files must Git-blob-match locally tested versions below before first fresh run.
- Honesty gate: **5/5** seeds × all **four** arms fully master honest case.
- One-bit gate: **5/5** seeds × each of **two**, **redundant_three**, **three** fully master one-bit lie; **one** withholds on contradicted readings.
- Complement gate: **5/5** seeds full mastery in **three**; never claim rank-2 uniquely determines the physical state.
- Mandatory negative-control publication for two-bit, false constraints, collusion and post-observation drift, including all confident errors. These controls do not disappear when a narrow positive gate passes.
- Do **not** claim increased efficiency because sensor read costs and informational capacity differ. Three full-rank checks supply enough externally trusted bits to encode the entire state.

## Source integrity at preregistration

All files tested in isolated Python 3.13.5 using an empty research package initializer, not original Mentra's Torch import tree. **133/133** scoped local unit tests passed (21 new V11 +112 earlier V5–V10). Full repository CI, neural training, GPU runs and GitHub Actions were **not** run.

| File | UTF-8 SHA-256 | Exact Git blob SHA-1 |
|---|---|---|
| mentra/constraint_rank.py | 2a116ae4e2b759fb7a78df01e5d63b91bf1ef1c63720cd7d8f94b1f39ff8cba3 | d37c85742a1d2a83b7ca15b56f6d37506b188f78 |
| mentra/constraint_rank_study.py | 105803e75e5e725e8a20865ef02b408731de523e0c9ff3430f8cbf915470c67b | b1cee61512b91793b6daeeeb9547e90c7c023596 |
| tests/test_constraint_rank.py | 64218c25229e9f4cadac564e69c641d62878e69529fda728672b7b82f8d19126 | 8b67d089529253ee21f6e567bce57611bca38490 |

**Fresh command, only after this preregistration is committed and exact Git blob readbacks match:**

\`\`\`bash
PYTHONPATH=. python -m mentra.constraint_rank_study --phase fresh --output docs/research/CONSTRAINT_RANK_V11_FRESH_RESULTS_2026-11-09.json
\`\`\`

No post-fresh tuning, protocol relabeling, seed substitutions or threshold changes. Any new experiment requires distinct held-out seeds and a separately preregistered amendment.
