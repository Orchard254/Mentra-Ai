# E137 — Discovery before reasoning: raw-text pattern miner (pre-run protocol)

Date: 2026-11-14. Research-only, isolated from Academy and E136 weights. E136's fact-ID canonicalization is the gap being addressed.

## Core hypothesis
A system can discover recurring lexical fragments and interchangeable entity slots from raw sentences, form provisional pattern representations, and use those representations to group unfamiliar entities by shared observations. Learning category membership is a separate stage; category names of two anchor examples per class are supplied at evaluation only, not during pattern discovery.

## Experimental constraints
- Learner receives only lowercased token sequences from full sentences; no generator entity field, feature_id, class or template_id. Word token boundaries are given, and synthetic worlds are deliberately controlled. Not a neural-neuron creation demonstration.
- Mine repeated n-grams and 4-6-word substitution windows; register candidate entity identities only when multiple independent substitution frames support them. Identify candidate recurrent context motifs from these inferred slots, not a prewritten list of category-specific properties.
- Two-pass pattern induction: (1) propose frequent context fragments and variable slots; (2) form entity-pattern incidence memory, use repeated cross-entity contexts as evidence, prune common/style-only fragments, and optionally build co-occurrence based relation associations. Candidate patterns that lack independent repeats remain provisional.
- 12 random world draws, 32 invented entities each, 4 latent groups, 224 raw observation sentences per world; 2 labeled anchor entities per group are used only at evaluation. Test 24 heldout entities/world (288 predictions); hard entities have fewer discriminative observations and more distractors.
- Multiple sentence wrappers; an explicitly separate style-perturbation evaluation must assess whether extracted relations remain stable when observation order and wording vary.
- Baselines: raw unigram/TF-IDF around query name, repeated surface n-grams without slot induction, raw-sentence TF-IDF nearest exemplar, programmed oracle feature Jaccard (upper bound), a shuffled-context no-relation control.
- Accept only if non-oracle detector beats both simple raw lexical baselines by at least 5pp on heldout entities, exceeds shuffled by at least 15pp, recognizes at least 90% of true query entity names and is within 10pp of oracle, and no large drop on hard subset. Report failures, not just accuracy.
- Exact dataset generation is audited: category feature lists define synthetic truth in the generator but never pass to the detector. Labels evaluated only after model predictions. Any category linkage shown in the output is based on anchor categories, not autonomous discovery of what 'animal' means.

## Scientific safeguards
No post-test hyperparameter changes or extra arms can be counted as confirmatory. If code or data defects emerge, preserve original failed result, precommit correction and rerun. Do not claim neural network training, full language understanding or a new Mentra model if this pilot remains a statistical pattern-induction baseline.