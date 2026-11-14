# E133 post-primary diagnostic amendment C — direct information sufficiency

Date: 2026-11-14. This is **post-hoc** after observing the negative A/B results. It is a separate diagnostic and must not be included in preregistered A/B claims or their pass/fail verdicts.

Question: If the three E132 heldout categories ARE explicitly supplied in varied grammatical passages, can copied E132 neural weights then recall those categories in the ORIGINAL standalone category prompts that do not exactly occur in supplementary training? This is **cross-phrasing recall of taught facts**, NOT inference of previously untaught relationships.

Intervention C builds on arm B's property sentences, adding 36 two-sentence class/property observations (goat=animal; tractor=vehicle; cactus=plant). In the additional sentences, the classifier uses 'a goat', 'a tractor', 'a cactus', while E132 tests use 'the goat', 'the tractor', 'the cactus'. Exactly identical whole test sentences are forbidden. Examples: 'The goat eats grass. A goat is a type of animal.' and 'The classification for a goat is animal. Today the goat drinks water.'

Keep fixed: the 3 authentic E132 parent seeds, exact 180 AdamW steps, learning rate .0008, 32 category + 32 property masks per step, original input vocabulary, old 216 fact questions and 27 category questions. Child weights trained in temporary copies and saved under a separate C filename. Do not change A/B checkpoints or primary results. Record old familiar accuracy to detect interference.

Interpretation: if C succeeds while B fails, the source's missing goat facts mattered to this architecture; it does NOT prove the network can't learn analogies. If C also fails, poor role extraction, token routing and/or training still likely. Neither outcome is a test of ontology truth from observation. A simple exact/lexical memory baseline should be considered as future comparator.