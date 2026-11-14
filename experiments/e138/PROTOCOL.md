# E138 — Relation-invariant pattern learning from repeated raw observations

Date: 2026-11-14. Pretraining protocol. Research-only, unrelated to accepted Academy model.

## Question
Can a model, given raw sentences about recurring pairs of unfamiliar identifiers, learn that different wordings express the same relationship without being taught the relation label? Can it distinguish reversed roles and negation, and beat trivial lexical matching?

## Dataset
Six directional relations; four paraphrases/relation, deliberately including active/passive/order-swapped and low-word-overlap formulations. 90 training entity-pair events per relation = 540 independent event groups, three independently worded raw observed sentences/group, total 1,620 sentences. Test on 24 entirely new identifier-pairs per relation = 144 events. Evaluation: 3,000 six-choice paraphrase equivalence prompts; 1,200 six-choice new-wrapper prompts; 1,200 role-swap and 1,200 negation pair diagnostics (separate).

The learning signal is same-observation-event grouping: two sentences recorded about one pair are positives; sentences about different pairs are negatives, with unavoidable false negatives if their unseen relation happens to match. Counterfactual pairs formed by swapping the entity placeholders are additional negatives. No latent relation code, category label, or inference answer is passed to the optimizer. Both entity names are normalized to stable A/B tokens using lexical sorting: this is **programmed entity normalization**, not learned word segmentation or syntax parsing. It also makes test possible on new names.

## Learner and budget
Three seeds 17,29,41. Token embedding 48; bidirectional GRU hidden 64/direction; mean+max pooling and 64-dimensional normalized vector. Pair classifier uses cosine similarity, fixed scale 7 and offset -1. AdamW LR .001, wd .001, 800 steps, batch 64: 32 same-event positives, 16 different-event negatives, 16 swapped-entity counterfactual negatives per batch. Only this fixed objective, not relation supervision. No updates after viewing test results. A fixed 20% of events may be used as training diagnostics but not hyperparameter tuning.

## Baselines
Random untrained same network, TF-IDF unigram and word bi/trigram similarity on the same normalized raw sentences, entity-identity-only chance. If feasible include count-based co-observation phrase co-occurrence baseline. Do not invent baseline output.

## Acceptance gates (all required)
Novel-pair six-choice >=75% for each of 3 seeds; new-wrapper six-choice >=65% each; role-swap discrimination >=65% each; negation discrimination >=70% each; and >=5 percentage points over strongest simple lexical baseline on novel-pair six-choice. Any gate failed = NOT QUALIFIED.

## Limitations
The learner is *given* the observation provenance grouping, a scaffold; it does not discover why utterances are about the same event. The synthetic finite paraphrase inventory and engineered entity placeholders are not general language understanding, neuron birth, fact retrieval, category discovery, sentence generation or lifelong learning. Role swap checks can be confounded by syntax. Train from scratch; preserve checkpoint SHA and first failure cases. Research-only draft; do not merge into main.
