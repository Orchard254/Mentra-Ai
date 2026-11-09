# Mentra V7 — Online Concept Revision, preregistration

**2026-11-09.** Research-only, additive to draft PR #26. This protocol was written after examining **development** seeds 19501–19503, but **before** running reserved fresh seeds **19601–19605**. No pre-existing V4/V5/V6/Foundation files or thresholds may change. Keep PR #26 draft and unmerged.

## Research question

Can an action-effect learner detect change **after initial learning**, immediately quarantine the affected action and action sequences, distinguish one transient erroneous reading from a durable change, learn a replacement from *new data only*, and preserve unaffected skills? Is cost-weighted hypothesis-directed monitoring superior to a preseeded random probe ordering under a common action-cost budget?

## Fixed study design

- Original three-bit/three-action environment and externally specified **22 candidate Boolean transition laws per action** from V6. Initial source is independently trained to mastery, frozen with a SHA-256 fingerprint. V7 uses stable identified sensor coordinates, truthful action identities and physical outcomes; **it does not address V6's sensor rewiring problem or adversarial coordinated false evidence**.
- V7 monitor retains a compact version space of alternative transition laws, no old labeled examples. For both monitoring policies, a **30 action-cost-unit budget per case**, action costs (1,2,3), evaluated on exactly the same seed/task pair. **Actual consumed cost can differ** because detection stops a run; this is common-budget, not always cost-matched observed expenditure. Baseline ordering is deterministic seed-shuffled. Active strategy picks maximum current alternative-hypothesis disagreement per action cost. Neither strategy observes teacher law IDs or held-out outcomes.
- A **single conflicting observation immediately quarantines** the affected action and any action sequence depending on it. Two repeat confirmations on the same action/state determine whether to (a) try recovery of original skill with two additional distinct-state revalidation checks after a transient reading, (b) attempt replacement learning, or (c) stay quarantined due to disagreement. No preliminary mismatch is ignored.
- For a durable change, the candidate replacement version space is fitted **exclusively from newly acquired post-change evidence** (the two confirmations + up to five additional selected action/state probes); two distinct input states are reserved before fitting for independent audits. A new version becomes available **only after both audits agree**, and its predecessor stays identifiable by fingerprint. If the grammar cannot express the change or audits contradict, refuse to predict the affected action. There is a cap of five version fingerprints, not unlimited history.
- Earlier original source remains byte-identical; no old examples are replayed. Action-specific isolation is an engineered dependency model; this is not a shared neural-network forgetting test.
- Score all 24 single-action states and 72 two-action combinations for each trial. **All 24/72 states are from the same tiny finite three-bit universe**, not novel continuous-world generalization.

## Exactly six scenarios × two monitoring policies × five fresh seeds = 60 trials

1. **NO_CHANGE**: zero false revisions; 24/24 single- and 72/72 two-action correctness and coverage.
2. **PERSISTENT_CHANGE_B**: newly observed change to conditional law for action B; verify quarantining, genuinely new-data fit, two held-out audits, healthy A/C retention, and final coverage/accuracy.
3. **PERSISTENT_CHANGE_C**: a separate changed conditional law and same retention/accuracy metrics.
4. **TRANSIENT_GLITCH**: deliberately alter one first monitor reading, followed by honest confirming and revalidation feedback; refuse premature publication and track extra physical cost.
5. **OUTSIDE_GRAMMAR_B**: deliberately return a two-bit-transformed result for B that a one-bit grammar cannot represent; examine whether monitor detects it, then require abstention rather than inventing a replacement. Report any missed detection / confident wrong predictions.
6. **LATE_UNOBSERVED_DRIFT**: change B **after all allocated monitoring**; this is a predeclared impossible-to-prevent-without-new-evidence negative control. Report confident stale errors explicitly as failures, not evidence for robustness.

## Acceptance and no-retuning gates

- **Retention/integrity:** immutable source fingerprint and zero old-example replay on **all 60** trials; all trial results included, even failed.
- **Stability:** NO_CHANGE has zero false revisions and full 72/72 two-step correct/covered on **all 10** seed×policy trials.
- **Recovery:** ≥4/5 full mastery per policy for each of B and C changes. Full mastery means **72/72 correct AND covered**, with two disjoint passing new-law audits.
- **Glitch:** ≥4/5 per policy restore old behavior with no revision and full 72/72 heldout outcomes.
- **Out-of-grammar:** all confident errors and incomplete quarantine counted as failures; no success claim if an unsupported revision is certified. Report detected/undetected separately.
- **Late drift:** count every confident stale prediction; **failure is expected** and must be retained.
- **Monitoring comparison:** present detections, detection cost, monitoring activations, realized action-cost units and recovery costs separately. Do not call active superior based solely on common budget. No post-hoc selection among the five fresh seeds.
- In addition to the six cases, manually run and unit-test a **two-successive-revision** developmental case (B then C), keeping original frozen.
- Original full repository imports/tests and GitHub Actions are out of scope. No neural optimizer, full-repo CI, Foundation owner gate modification, or merge.

## Frozen locally tested source locks

Development: **18/18 V7**, **18/18 V6**, and **17/17 V5** isolated Python 3.13.5 tests passed (=53/53). Full original repository not tested.

| File | SHA-256 of locally tested UTF-8 bytes | Git blob SHA-1 expected |
|---|---|---|
| \`mentra/online_concept_revision.py\` | \`06ef6cf425c0d4399052eabc430338bd74f4dd58a027648b1bb8e0816b19cf66\` | \`f92a434e0966a861cc2931d107ae5126a47cded8\` |
| \`mentra/online_concept_revision_study.py\` | \`2eec0336a19790c86409bd524839d8d10993f02ccdde736ec06d93f31c78d68d\` | \`fabbcf6a66abbcfc30932cfe322dfc6e5a1affcd\` |
| \`tests/test_online_concept_revision.py\` | \`1b1a631e9743f3dd90e06ced1f0c9224a413bf030480d656106cb1cf9bbca285\` | \`42482cc93f1cedb0f2db4a23197ab684147207d7\` |

**Reserved execution command (only after the three exact blobs are verified on PR #26):**

\`\`\`bash
PYTHONPATH=. python -m mentra.online_concept_revision_study --phase fresh --output docs/research/ONLINE_CONCEPT_REVISION_V7_FRESH_RESULTS_2026-11-09.json
\`\`\`

No tuning or edits to these three source/test files after reserved scoring. Any later protocol correction must be clearly marked as an amendment and scored on different fresh seeds; this run never becomes another independent replication by replay.
