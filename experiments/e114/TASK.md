# E114 experiment contract — learned skill-to-skill help

- **Hypothesis:** A learned decision process can ask a frozen skill for advice and accept only beneficial corrections, matching or outperforming the fixed E113 rule on genuinely held-out word identities without corrupting existing correct answers.
- **Actual parent:** E113 frozen research-lineage E106 surrogate: six earlier frozen neural modules + E112 word-memory head, 149,039 parameters, three source seeds. No original E105/Academy checkpoint.
- **Allowed modification:** New 1,250-parameter gate only. All old modules, file bytes, model hashes, outputs and previous tasks must remain unchanged.
- **Inputs:** Frozen E109 output character probabilities and (after a learned request) a frozen E112 memory proposal produced by E113's one-mask candidate generator. No correct spelling is visible to the gate at inference.
- **Data:** Separate train / development / heldout gate word identities; OOV near-bank hard negatives; second OOV confirmation disjoint; historical greedy E109 failures retained and scored separately from *artificially induced* E109 non-greedy substitutions.
- **Controls:** always reject, always accept, E113 hand-tuned rule, and prefer-highest E109 probability. Retrospective E113 threshold disclosed.
- **Success gate (preregistered at implementation):** Improve or match E113 on heldout known-word repair accuracy, show no additional damage to correct OOV inputs, and retain both real historical corrections. If not, mark research negative; do not merge.
- **Outcome:** FAIL: E114 382/468 vs E113 457/468 on heldout known-word induced errors; E114 0 vs E113 2 genuine historical repairs; E114 safer on separate OOV near-bank decoys (zero vs five damaged outputs). Previous weights and probes frozen.
- **Release decision:** DRAFT / RESEARCH ONLY / NO MERGE / NO ACADEMY PROMOTION. GitHub Actions credit exhausted; local focused tests only.