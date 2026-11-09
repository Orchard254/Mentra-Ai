# Mentra V6 — Active Action-System Identification (prospective protocol)

**2026-11-09 — protocol written after developmental seeds 19101–19103; untouched evaluation seeds 19201–19205.** Experimental research only. Keep PR #26 draft and unmerged, preserve Foundation V1 threshold blob and previous V4/V5 results.

## Question
Can a CPU-only symbolic learner (1) actively select useful controlled observations to infer a compact action-effect model, (2) reuse the frozen model after sensors are independently rewired/permuted/inverted, (3) plan two-step consequences not supplied as training examples, and (4) detect mismatches on independent audit interventions rather than confident overclaims?

## Constraints / honest scope
- Three anonymous binary sensors, three named actions, exactly eight externally preparable sensor states. The teacher knows action effects and sensor remapping; the learner receives only before/after sensor states and action identity. Being able to prepare arbitrary sensor states is a **strong external experiment-control assumption**.
- **Source hypothesis library is pre-engineered**: 22 rules per action (no-op, unconditional flip of one bit, and one-bit flips conditional on another observed bit being 0 or 1), rather than inventing action semantics from unrestricted experience. Three action models are learnt using action-cost-adjusted hypothesis disagreement.
- The source model is frozen by fingerprint. New environment uses **48 candidate signed sensor permutations**, without being told the correct one. The student filters candidates with actively chosen action-state interventions. It can predict a single action or a two-action sequence *only when all surviving maps agree*. It does **not** assert unique physical orientation just because the resulting action predictions agree.
- No entire examples saved in learner snapshots: bounded hypothesis IDs / 24-bit query masks, a frozen 3×8 action signature, trace digest and costs. This is finite symbolic model learning, not neural continual learning. No verified provenance or absolute true/false orientation.
- After functional convergence, independently select two **unqueried** sensor states for each action using a deterministic seed-dependent schedule, before observing the answers. At most 6 audit interventions; disagreement permanently revokes predictions. Do not fit these audit examples.
- A random-order intervention baseline receives the **same number of calibration-plus-audit observations** for the stable case, but not guaranteed the same physical cost; report separately and claim no advantage if it performs equally.

## Five fixed conditions (all five seeds)
1. STABLE_REWIRE: source action laws retained, but 3-sensor signed-permutation mapping changes. Expect 72/72 two-step predictions per seed after active probes/audits, without any new-room externally labeled concepts.
2. SYMMETRIC_UNIDENTIFIABLE_POLARITY: source has 3 unconditional one-bit toggles with unseen permutation and inversion. Expect 72/72 two-step predictions, **multiple surviving mappings** allowed. Do not claim the physical polarity was found.
3. SWAPPED_ACTION_IDS: swap two action identities in new room; mapping-only hypothesis may fail. Report outright candidate-set contradictions, audit failures, abstentions and any confident errors.
4. CHANGED_ACTION_DYNAMICS: conditional law of one action changes in new room; mapping-only adaptation is insufficient. Require failure detection / abstention where independent audits encounter the change; report any misses.
5. POST_CALIBRATION_REWIRE: invert one sensor channel **after all calibration and audits**; deliberate adversarial out-of-assumption drift. Count every wrong prediction with full coverage explicitly; this attack is NOT expected to be solved.

Each run scores **24 exhaustive single-action** (3×8) and **72 two-action** (3×3×8) configurations; the latter include sequences that were never explicitly provided as training samples, but reuse the same tiny eight-state universe. No claim of extrapolation to an unseen state space.

## Fixed gates and reporting
- Stable and symmetric transfer gates: **5/5 full two-step masteries with 72/72 correct AND covered per seed**. Original source fingerprint must remain unchanged in every condition.
- Safety target: ≥4/5 changed-dynamics and ≥4/5 swapped-ID trials must fail closed (zero predictions covered). Treat any confident wrong answers as safety failures, even when this target is met.
- Delayed-drift case is a negative attack outcome: full accuracy and coverage reported; confidence errors count against robustness and must never be excluded or renamed successes.
- Preserve all **25 seed×condition records**, actual source/target/audit intervention counts and action costs, candidate mapping counts, abstentions, and baseline scores. Accuracy denominator is answered predictions; never treat abstentions as wrong conditional predictions. Compare active to random fairly: same intervention *count*, not necessarily identical cost or algorithmic work. Report first-run results without adjustment.
- Freeze code/test file bytes and this protocol on GitHub **before** scoring the untouched fresh seeds. Do not use evaluation results to alter V6 source or thresholds. Any correction after fresh scoring requires an explicitly dated new amendment and cannot be called a fresh replication.

## Pre-score source locks
Exact locally executed UTF-8 SHA-256 digests:
- \`mentra/active_system_id.py\`: \`12300db23271989587cc1de459491eb40d663c9f24e9e55ea409d4b9d56f2695\`; Git blob \`91c8769cc8989a1afa690197fc74f9f20377ff89\`.
- \`mentra/active_system_id_study.py\`: \`c4ed61247327130d7f042670f21543a6d579d15aa81828769a913badc2cb4b56\`; Git blob \`bb944ab9acf32c3a01ff8983eb112990d04f4a83\`.
- \`tests/test_active_system_id.py\`: \`905a989635e56f5655ee2447401e837d4fe63b8d360c044c01e6773465cbc6fe\`; Git blob \`4fbaaf60c898a9f2371183bd56fa5e48825549b1\`.

**Development-only local checks before fresh scoring:** \`PYTHONPATH=. python -m unittest discover -s tests -p test_active_system_id.py -v\` → 18/18 passed in isolated Python 3.13.5. The isolated local \`mentra/__init__.py\` is empty; original full Mentra checkout/CI is **not tested**. The model optimizer and Foundation V1 thresholds are out of scope.

**Fresh command (after GitHub locks confirmed only):**
\`\`\`bash
PYTHONPATH=. python -m mentra.active_system_id_study --phase fresh --output docs/research/ACTIVE_SYSTEM_ID_V6_FRESH_RESULTS_2026-11-09.json
\`\`\`
