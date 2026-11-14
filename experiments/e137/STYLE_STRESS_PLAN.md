# E137 style stress — exploratory, fixed before running

After initial E137 and the single E137b unsupervised pruning correction, assess how the unchanged learned pattern miner handles 12 independently generated worlds numbered 200..211. Synthetic facts/latent classes are unchanged from the original generator, but every sentence gets one of six grammatical surface presentations, including interposed clauses and anaphoric phrasing. No learner code changes, no new features, and no model fitting to hidden labels. Ground truth remains known only to evaluator.

The exact six surface forms are:
- `Today observers stated that the {entity} {fact}.`
- `As noted in the log the {entity}, according to witnesses, {fact}.`
- `According to local notes {entity} {fact}.`
- `A report about {entity} stated that it {fact}.`
- `It is documented that the {entity} {fact}.`
- `The {entity} {fact}, as observers confirmed.`

Note: not all combinations of fact and style are perfect natural language; this is a controlled stress test of word order and intervening clauses, NOT human language comprehension. At minimum report entity-slot induction recall and heldout-category accuracy for original and pruned motifs, raw unigram baseline and programmed oracle. If the method fails, record rather than tune. No success gate is retrofitted to this exploratory stress.
