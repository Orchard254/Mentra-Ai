# E137b post-result exploratory diagnostic (NOT a change to original acceptance gate)

The E137 primary experiment failed its precommitted gate: 197/288 vs raw unigram baseline 271/288; most commonly mined motifs were redundant overlapping substrings of cross-category incidental observations, e.g. `is noted by observer`, `is noted by`, `noted by observer`, etc.

**One frozen, testable unsupervised correction:** use all E137-discovered candidate motifs, but (1) merge any pattern motifs that have identical sets of matching entity IDs and where one is a contiguous substring of a longer motif; keep the longest; (2) weight a retained motif by `log((N+1)/(df+1))`, not `log((N+1)/(df+1))+1`, so ubiquitous observations carry weight zero. No class labels or oracle property IDs are used for motif pruning. No new network training. Keep all original results unchanged.

Run this single fixed correction on (A) the original 12 worlds, for diagnosis, AND (B) an independent set of 12 generated worlds indexed 100..111, unseen at the time the rule was written. Compare with raw unigram, raw 2-3gram, oracle properties, shuffled patterns. Report both; any improvement is exploratory because original failures prompted the change. Do not silently tune further or claim emergent semantics. Inspect residual errors and limitations, including varied syntax still sharing `the ENTITY FACT` ordering.
