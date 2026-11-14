# E123 task contract — no explicit terminal, conflicting and unreliable evidence

Research-only continuation from saved E122, not a modification to `main` or an approved single Mentra student.

**Hypothesis:** A newly trained local policy can use two independent pieces of confidence-scored evidence plus a frozen graph matcher to decide CONTINUE/ANSWER/INSUFFICIENT/CONFLICT when the earlier explicit terminal marker is absent. The policy should apply beyond 1–3 trained hops to 4–10 hops, and identify contradictory or duplicated evidence.

**Nonnegotiable restrictions:** Restore real saved E119/E120/E121/E122 checkpoint lineages for each seed; never train or overwrite their parameters; do not pass `gold`, `mode`, `requested_depth`, a terminal flag, or exact task-oracle decisions to neural inference. Synthetic gold labels may supervise training and score tests. A programmed outer loop, matching-friendly representations and explicit two-witness schema remain admitted architectural assistance.

**Dataset:** Seven synthetic episode modes (`answer`, `missing`, `edge_conflict`, `witness_conflict`, `duplicate`, `weak`, `early_answer`). 840 teacher episodes/seed at depths 1–3 and 12 nodes; dev 210 per seed from E121 parent-heldout development roots. True witness agreement demands two **different source IDs** and both confidences >=0.70. Ambiguity can arise from equally credible conflicting witnesses or multiple competing graph links. Missing/insufficient results when no supported answer and no usable next edge. Near-threshold heldout confidence cases are generated separately.

**Model:** one new 3,364-parameter MLP per saved ancestor seed 1301,1302,1303. Input 17 engineered local features including E121 frozen match scores and witness confidence, value agreement and source independence, **no explicit end flag**. 400 AdamW steps at fixed seed; checkpoint selected by dev macro recall every 25 steps. All old heads frozen.

**Exams:** predeclared heldout alias, heldout parent, 48-node longer graph (up to ten hops) and near-threshold 48-node graph. Strict correctness requires *decision type and node*, plus *answer ID* for answers. Strong benchmark: exact symbolic oracle, deterministic rule using same feature signals, naive single-witness criterion, E122 stopped gate without its terminal flag, E123 with witness/graph ablations, untrained E123, counterfactual evidence/source/value edits, and 96-node post-hoc stress.

**Do not claim:** no real-world knowledge, unseen predicate language understanding, autonomous recursion discovery, robustness at .70 confidence threshold, or solution to catastrophic forgetting. The original E105 student binary is unavailable, so this is continued **E106 surrogate research**, not official Academy qualification.

**Success evidence:** strict test results, useful ablations, actual frozen parent SHA fingerprints, reproducible CPU training, comparison with exact logic. Fail honestly if hand-coded logic wins.