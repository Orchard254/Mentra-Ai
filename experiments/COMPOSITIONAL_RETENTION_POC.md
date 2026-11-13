# Bounded compositional retention — isolated proof of concept

**Status:** exploratory synthetic study; NOT an authorized official N2.1/F1→F2 experiment and NOT a catastrophic-forgetting solution claim.

## Hypothesis

A two-symbol JOIN operation can be learned by reusing stable primitive representations while the old identity skill remains unchanged. We need not allocate a separately trained representation to every resulting pair.

## Protocol

1. Learn embeddings and a symbol-identity head for ten symbols: ABCDMNOPRW.
2. Snapshot SHA-256 of the foundation parameter tensors.
3. Freeze the entire foundation (no old-label rehearsal during JOIN training).
4. Train two learned linear output heads using the ordered pair of embeddings. Output the two symbols in their original order.
5. Train on 70 distinct pairs out of 100, test only on 30 never-seen pairs including MA, CO, OW, BR, RO, WN, NC and AM.
6. Fixed bounded budgets: 200 foundation steps, 500 JOIN steps. No recursion, generation loop or self-training.
7. Verify held-out generalization, initial untrained control, old-skill accuracy and unchanged foundation parameter digest.

Commands:

    python experiments/compositional_retention_poc.py
    python -m pytest tests/experimental/test_compositional_retention_poc.py -q

Tests cover three independent seeds: 20261113, 20261114, 20261115.

## Local sandbox evidence

Ad-hoc independent CPU execution tested five seeds, 20261113–20261117; each achieved:
- 100% symbol identity before and after learning JOIN.
- Exact unchanged SHA-256 foundation tensor fingerprint.
- 100% JOIN accuracy on 30 withheld pairs.
- 0% initial untrained JOIN accuracy for four seeds; 3.33% for one.
- Held-out examples MA, CO, OW, BR, RO and WN correctly reconstructed.

These are small synthetic outcomes. Frozen old weights guarantee that an isolated old skill remains intact; the challenge of acquiring meaningful F2 while retaining F1 has not been addressed.

## Limitations and hard safeguards

- The symbol task is not the officially accepted F1/CODE model.
- JOIN is architecturally restricted to exactly two output slots. It has not learned recursion, general object composition, word semantics, or explanations.
- No compute-matched fully-shared-weight comparator is included.
- No official student checkpoints, sealed exams, N2.1 protocol, main branch, or PR #85 modified.
- No autonomous experimentation or open-ended simulation. Resources and output size are bounded.
- Never merge or use this as evidence of overcoming catastrophic forgetting without subsequent registered experiments.

## Proposed next gate

After owner review, design a separate pre-registered test using a genuine accepted F1 parent and a meaningful held-out F2 task, with shared-weight and frozen-core baselines, resource accounting, failure gates, and independent scoring. Do not modify the frozen N2.1 treatment.
