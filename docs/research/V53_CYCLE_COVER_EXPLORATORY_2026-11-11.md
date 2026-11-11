# Mentra V53 — development-only cycle-cover verifier candidate

**Status:** exploratory, draft, unmerged. Based on V52 research head \`7459cc05\` on PR #26. This is a detect-and-refuse candidate, NOT an equivalent replacement for V52 majority repair. **Do not run protected seeds 64801–64805, merge, or declare a breakthrough.**

## Question and threat model

V52 bought two additional answers for every uncorroborated parity-graph bridge. V53 asks whether existing action and verifier graph *topology* lets a smaller set of freshly paid cross-links create cycles that challenge many existing answers at once.

The planner contracts action edges, finds multigraph bridges by edge ID, contracts already cyclic components, and connects DFS-ordered leaves of each resulting bridge tree. It uses only endpoints of training-set verifier claims, not unknown truth labels or original equality bits. The simulator alone answers each new query and charges it as one more verifier answer.

If the full signed graph starts consistent and at most **one** answer is corrupted anywhere in the combined verifier evidence, every original and newly-added edge lies on a cycle. A wrong bit must cause a contradiction, so **the whole calibration refuses**. V53 does *not* know which edge is wrong and cannot repair it. Multiple/correlated errors may cancel; action-ID or grammar mistakes are outside this guarantee. V52 offers different repair semantics and a different threat model.

## Gate and accounting

Run on existing development seeds \`64701,64702,64703\` and two separately calibrated codebooks A/B (these are *not* six independent new seeds). Each calibration already pays 256 action triplets and 64 initial verifier bits. Report additional V53 queries, original-claim repeat count, symbolic graph cost, 48 downstream task labels, and V52's extra-query cost on identical pools.

\`\`\`bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_active_cycle_v53_standalone.py' -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_v53_cycle_queries_dev \
  --seeds 64701 64702 64703 --codebooks A B \
  --output artifacts/v53_cycle_cover_dev.json
\`\`\`

**Promotion requirements:** all six clean development calibrations complete six-task chains (3,840/3,840 new answers), all 384 one-at-a-time original verifier flips plus every new-query flip must refuse, no silent acceptance, and measured V53 query count below V52 cost for the same pools. An authentic CI pass and exact remote Git blob verification are required before reporting these as reproduced results. Standalone graph tests alone do not satisfy the gate.

**Decision rule:** if gate passes, retain V53 as an optional *detection-first* mode only. Compare recovery probability and expected retry expense under realistic independent and correlated oracle failures before considering replacement of V52. The central Mentra goals—genuine transferable representations, causal reuse, shared-weight retention and decreasing total learning costs—remain unsolved.
