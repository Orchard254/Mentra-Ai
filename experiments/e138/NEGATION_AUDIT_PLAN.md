# E138 second post-result reliability check — before running

The first auxiliary audit found that a graph of co-observed normalized sentence templates scores 3000/3000 on the main test, and 3000/3000 normalized query strings had appeared in training. A shuffled-pair neural seed17 scores 0/3000. Correctly grammatical negation wrappers beat positive counterpart for >95% of comparisons across original seeds, but this may be a **novel-prefix / length cue**, not learned negation.

One final, frozen, no-training test:
- For 1200 already selected positive pair queries, compare the same positive fact prefixed with `it is true that` against the **identical fact** prefixed with `it is not true that`. This equalizes most wording and introduces one explicit negation word. Report each saved seed. 
- Independently compare the identical fact with a non-negating prefix `one witness said that` against the unprefixed fact, recording how often the network favors the unprefixed original; this tests generic wrapper aversion.
- No optimizer updates, no new hyperparameter choices, no post-hoc requalification. Any apparent success remains a tiny synthetic compositional stress, not semantic negation competence.
