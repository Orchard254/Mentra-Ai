# E132 pre-rerun amendment — repair grammar in synthetic observations

The initial frozen-protocol implementation ran three seeds and exposed malformed subject-verb combinations (e.g. “we watched the cow eats grass”) and incorrect use of “a animal”. These are **data-construction defects**, not a reason to tune neural parameters or ignore failed results. Retain initial run as `RESULTS_A0.json`; it is invalid as a test of well-formed varied sentences.

Before rerunning, replace sentence templates only:
- “we watched the {entity} {verb} {obj}” -> “we observed that the {entity} {verb} {obj}”
- “outside we watched the {entity} {verb} {obj}” -> “outside we observed that the {entity} {verb} {obj}”
- “at home we watched a {entity} {verb} {obj}” -> “at home we observed that a {entity} {verb} {obj}”
- “people call the {entity} a {kind}” -> “the classification for the {entity} is {kind}”
- “we classify the {entity} as a {kind}” -> “the category of the {entity} is {kind}”

No model hyperparameters, number of seeds, masks, training budget, retrieval parameters, acceptance criteria, or target facts are changed. Dataset remains authored synthetic text, not human natural-language material. Recreate all checkpoints from scratch after this amendment. Preserve the original failed run separately.

The initial toy neural model's first run performed substantially worse than a TF-IDF retrieval baseline and its learned-embedding working memory did not rescue it. This fact must remain visible in the final report even after the grammar repair.