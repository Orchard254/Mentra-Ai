# Mentra V23 preflight — blind, non-transductive skill reuse (development only)

Date: 2026-11-10. Branch: research/concept-formation-v1-2026-11-09, draft PR #26. This is a newly implemented research preflight, **not a completed prospectively locked fresh-seed study**.

## Why follow V22

V22 correctly achieved 260/360 correct and 0 wrong answers on unchanged tasks, but the learner saw the precise twelve unlabeled future request states, and the teacher constructed the forty witness candidates with guaranteed positives for all modeled clauses. Its equally informed nonadaptive fixed policy tied the adaptive policy. It also made wrong confident predictions under 5-literal out-of-grammar rules, deception, and post-check drift. V22's adjudication and evidence are not changed.

V23 removes the future-request list entirely from the learner interface and treats the witness candidate pool as externally supplied. The next study harness **must select the pool without consulting the teacher rule, target labels, or future requests**, then prove split provenance. The module deliberately reports witness_pool_provenance_verified=False because the module cannot attest to how its caller constructed the pool.

## Prototype implementation and bounded scope

- mentra/blind_reuse.py implements the 401-hypothesis version space: unchanged frozen bank plus all 160 three-literal and 240 four-literal exception flips on six already-given binary coordinates.
- Three budget-matched policies: blind_active (feedback-conditioned global Gini), blind_fixed (same global Gini, precomputed under hypothetical unchanged feedback), and blind_random.
- Exactly 12 ordinary supervised labels and 20 distinct witness labels per trial, with a pool of 40 unique states disjoint from ordinary observations. Future request inputs are not passed to the constructor or query selector; only genuinely unobserved requests may be predicted after collecting all evidence.
- Any disagreement with the frozen skill prevents its reuse. If all hypotheses are contradicted, the module records a family conflict and withholds predictions. An externally received drift notification invalidates previous evidence, but automatic drift detection is **not** implemented.
- No observations, teacher-rule IDs, neural weights, or prior-skill examples are changed during certification. The bank is copied and fingerprinted. The device does not learn a new concept when a rule is contradicted.

## Local evidence (not original-repo integration)

15/15 isolated pure-Python scope tests passed on 2026-11-10. They cover input validation, label budgets, unseen-request enforcement, nonadaptive scheduling, consistency, contradiction refusal, explicit invalidation, and frozen-bank fingerprints. These tests use an explicit synthetic Boolean bank, **not a trained MentraLM**, and are not fresh experimental replication. Original full-repository tests and GitHub Actions have not run.

An exploratory twenty-seed synthetic unchanged-task diagnostic with uniformly shuffled, non-teacher-stratified partitions yielded blind_active 226/240 correct-covered, blind_fixed 226/240, blind_random 59/240; no inferential or native-neural claim follows. The synthetic bank is a trivial known binary coordinate. This diagnostic is not a sealed study, and these seeds (49301–49320) must not count as fresh replication.

## Before a fresh study

1. Build a teacher-independent split generator, log the split generation order and absence of guard/label inputs, and test that changing the hidden rule cannot change ordinary/witness/request coordinates for the same seed. Study code must distinguish teacher-coherent deception from honest rules and explicitly label unavoidable unobserved drift.
2. Use the repo's original native MentraLM source and trained frozen neural operator on disjoint future seeds (proposed 49401–49405), and verify fingerprints and full-domain neural accuracy. Do not silently replace failed seeds or checkpoints.
3. Finish developmental controls first, then **commit and read back an immutable protocol with exact file Git blobs, seed list, costs, budgets, and predeclared gates before any fresh seed is used**. A new preregistration, not this preflight, must authorize fresh evaluation.
4. Compare all three policies on matched random partitions for UNCHANGED, THREE-, FOUR-, FIVE-LITERAL exceptions, two combined rules, one corrupt witness, coherent deceptive feedback, and post-certification drift. Report per-case correct/answered, possible, wrong, refusals, and cost; compare at the independent neural-seed level.
5. Run the entire original repository CI, not only these tests. Track all current teacher-label uses, any additional unlabeled CPU search cost, exact native training optimizer steps, and separate marginal vs cumulative costs.

**Non-claims:** no autonomous feature discovery, guaranteed out-of-class safety, authenticated feedback, future drift detection, decreasing total learning cost, or lifelong shared-neural-weight retention. No changes to Foundation V1 or previously frozen decision thresholds. Keep PR #26 open/draft and unmerged.

## Preflight addendum: teacher-independent partition generator implemented

Later on 2026-11-10, mentra/blind_partitions.py and tests/test_blind_partitions.py were committed to the same draft research branch. The seed-only split makes exactly 12 ordinary, 40 witness and 12 future inputs by shuffling all 64 finite-domain states. The source accepts only a seed; it has **no teacher rule, case, labels or future-request inputs** to stratify by, and records the full permutation SHA-256. It does not provide hidden-rule-aware filtering or guaranteed positive witnesses. The verifier still reports witness_pool_provenance_verified=False because it cannot validate other callers.

**23/23 local, isolated pure-Python V23 invariant/preflight tests PASS** (15 original plus 8 partition tests). GitHub readback exactly matched the tested blob identities: partition source 8483475101d3e028b58f8e8e45b2a62c91111946 and partition tests 48ce80dc87d0bedd626a00b9c610b67bacee4035. No original full-repository test invocation, native neural training, new reserved seed evaluation, or seal of V23 fresh gates yet. The next research step is integrating this generator with the actual neural source and operator runner, and only then preregistering and conducting a separate fresh experiment.
