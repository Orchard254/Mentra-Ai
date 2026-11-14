# Mentra E113 — bounded cross-skill failure repair (research contract)

**Owner authorization:** "I now leave it you to experiment" following E112's 206-case unchanged-error retest and a proposal to let missing-letter knowledge repair reversal failures.

**Hypothesis:** Previously trained E112 masked word memory can be reused after a frozen E109 reversal model to correct a limited set of prior E109 spelling mistakes without changing parent weights. Test whether reuse adds accuracy and whether it can abstain on unfamiliar inputs.

**Single bounded outcome:** Run a read-only cross-skill composition with a transparent confidence gate; do not train a new model or alter the official Mentra Academy curriculum. Show original errors, true fixes, false repairs, disjoint confirmation vocabulary, comparison to a trivial lexicon, parameter count, costs, and checkpoint ancestry.

**Acceptance/rejection conditions:** No old weights changed; no observed regressions on E109 prior 405 real + 405 nonce cases or the first fresh set; demonstrate actual corrected prior E109 mistakes, or record a negative result. Compare against matched simple wildcard/lexicon and direct Python reversal; assess unrelated E108 POS and E111 cloze as unchanged rather than claiming they improved. Reject any component candidate that changes correct answers more often than it repairs wrong answers. If a threshold is selected after seeing errors, identify it as retrospective development tuning.

**Scope/provenance:** Saved E106 surrogate -> E108 Stage A -> E109 -> E110 -> E111 -> E112 memory. Original E105 weights unavailable. Only 4–12 lowercase letters, one-position substitutions within a 114-entry remembered spelling bank. F1-F4/K0/K1/K2 official qualification remains blocked.