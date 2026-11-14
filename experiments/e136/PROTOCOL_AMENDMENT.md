# E136 grammar-only correction — recorded before rerun

2026-11-14. The initial fixed-protocol run revealed some incomplete grammatical predicates in generated observations, e.g. "The x found on farm", "The x next to a fence", "The x noted by observer a", "drives roads", "takes sunlight", and "blooms flowers". The user’s hypothesis concerns varied sentences, so we preserve the first run as diagnostic only and correct grammar before the final comparison.

Initial run is retained in `initial_run_a0/RESULTS.json`, `initial_run_a0/SUMMARY.json`, `initial_run_a0/RUN.log` and nine original checkpoint binaries inside the companion ZIP; it will not be used as the primary result.

Only feature text forms change: sleeps in barn → sleeps in a barn; drives roads → travels on roads; takes sunlight → absorbs sunlight; blooms flowers → produces flowers; found on farm → is found on a farm; seen outside → is seen outside; near water → is near water; next to a fence → is next to a fence; painted green → is painted green; observed in town → is observed in town; seen in a photograph → is seen in a photograph; noted by observer x → is noted by observer x.

No changes to entity/category assignments, feature counts, number of observations, split, optimizer steps, architecture, objective, seeds, controls, metric definitions, or preregistered success gate. Models are retrained from scratch after the correction. The canonical extractor still reads generator-supplied relationship metadata, not raw free-form language.