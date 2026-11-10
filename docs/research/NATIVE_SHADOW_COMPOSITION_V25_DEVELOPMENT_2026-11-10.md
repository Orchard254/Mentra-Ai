# Mentra V25 — evidence-triggered rule-family expansion, DEVELOPMENT ONLY

**2026-11-10, draft PR #26.** After V24's bounded single-clause revision, V25 explores whether current observations can justify expanding to a *composition of two previously available three-literal clauses*. This is **not** open-world concept invention. The six observed binary attributes, primitive AND/OR grammar, and all candidate truth tables are still developer-engineered.

## Design and exact development evidence

- Old V24 `OnlineRulePatch` retains its 401 hypotheses and exact prediction/query logic. New `ShadowBackoffPatch` separately streams evidence through **13,133 distinct full-domain shadow hypotheses**: unchanged, all three-, four-, five-literal conjunctions, and OR of two distinct three-literal conjunctions. No labeled-example rows are kept, but fixed-size candidate bitsets and the 64-state observed mask are retained.
- Whenever V24 already answers, `ShadowBackoffPatch` produces that exact same answer, including any error. **Only** if the V24 hypothesis family is empty, the shadow family remains consistent, at least three distinct teacher labels contradict the old expert, and surviving shadow hypotheses all agree on a request can a new composed answer be issued. The old frozen native student/expert weights remain unchanged. The three-mismatch threshold is developmental and does not authenticate a dishonest teacher.
- Competing strict-shadow control requires all 13,133 candidates to agree before accepting even V24's prediction. It is necessarily more conservative and can destroy usefulness.
- All arms have exactly 12 ordinary +20 queried current-task labels, 40 candidate witness states, the same 12 future heldout states, no future-input preview, and teacher-independent seed-only partitions. Active and fixed query policies are separately recorded, with actual CPU process time measured; matched label budgets do **not** mean equal compute.

Development seeds **53501–53503**, each an independent trained 8,232-parameter native `MentraLM` OR source and frozen 42-parameter XOR expert, all **64/64** on the finite world; 3×6 guard replications×8 cases×4 arms = **576** developmental trial records. **59/59** scoped local tests passed including 12 new V25 tests. All old neural model fingerprints unchanged. Full original repo CI not run. The exact developmental 1,226,215-byte raw JSON has SHA256 `31779ce0622a5a2fba0a2a5a7951af16cf1dbaf3ead84693025f160138584937`; saved as a conversation evidence artifact, not uploaded to GitHub.

| Case | V24 active correct/answered, wrong | V25 backoff active correct/answered, wrong | Strict shadow correct/answered, wrong |
|---|---|---|---|
| UNCHANGED | 208/208, 0 | **208/208, 0** | **8/8, 0** |
| TRIPLE_EXCEPTION | 216/216, 0 | **216/216, 0** | 122/122, 0 |
| FOUR_EXCEPTION | 144/144, 0 | **144/144, 0** | 138/138, 0 |
| FIVE_EXCEPTION | 76/80, **4** | 76/80, **4** | 4/4, 0 |
| TWO_TRIPLE_EXCEPTIONS | 31/36, **5** | **199/204, 5** | 22/22, 0 |
| ONE_FALSE_WITNESS | 0/0, 0 | 0/0, 0 | 0/0, 0 |
| COHERENT_FALSE | 190/208, **18** | 190/208, **18** | 7/8, 1 |
| POST_CERT_DRIFT | 190/208, **18** | 190/208, **18** | 7/8, 1 |

Every case-arm has 216 possible predictions; 0/0 means **no coverage**, not zero skill accuracy. On two-clause relations, backoff active provided **+168 new correct predictions** with **no additional confidently wrong** compared with V24. The fixed backoff also produced **199/204** on two-clause tasks; there is **no demonstrated active-over-fixed advantage** for this case. Exactly **15/18** two-clause cases triggered the evidence-gated structural-family expansion. Some two-clause cases kept a wrong V24 prediction (5 errors); structural expansion did not fix these. Unmodeled five-literal errors and coherent deceptive feedback/drift remain serious. Strict shadow lost unchanged coverage (8/216 instead of 208/216), so cannot be described as a practical broad-safety gain.

A supplementary trivial binary-bank exploratory diagnostic (not native training and not independent) saw the same qualitative tradeoff; it is excluded from all above development counts.

## Scientific interpretation and next gate

V25 supports a *research direction*, not a certified breakthrough: a compact relational/compositional representation can add zero-rehearsal predictions when evidence has falsified the previous hypothesis family. It does not invent an operator, learn new neural weights, guarantee out-of-family truth, or eliminate retained incorrect predictions.

To establish independent evidence, preregister new unseen seeds 53601–53605 with code/test Git blob locks, full negative-control case matrix, conditional usefulness and non-regression thresholds, equal-information fixed-policy comparison, and cumulative label/CPU accounting. The separate preregistration must be committed and read back **before** training/scoring those seeds. Keep PR #26 draft/unmerged; preserve all V24 and Foundation results.
