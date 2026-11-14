# E139 — final research-stage experiment: provisional relationship memory
Date: 2026-11-14. Pre-execution protocol. Research only; accepted Academy student and E138 model parameters untouched.

## Hypothesis
If new language patterns are accumulated as *provisional* evidence-bearing links to established observations, a machine can integrate a previously unseen expression over repeated independent experiences, use it on fresh entities, and avoid immediately treating one noisy association as confirmed knowledge. This can be implemented without dynamically creating new neural units. The purpose is to identify a BUILDABLE minimum mechanism, not prove understanding.

## Fixed stimuli and separation
Use six E138 toy directional relations and 4 known expressions per relation. Each relation has exactly one new expression NEVER present in the frozen E138 experience, plus fixed generic wrapper variants. Direction and entity identity are normalized by the same explicit placeholder convention as E138. This normalization is PROGRAMMED and not learned. E138's known-expression co-observation components are recovered only from raw training event groups; no hidden relation labels are supplied to the provisional learner. Ground-truth relation IDs are evaluator-only.

For each held-out new expression and each participant orientation, stage evidence on two separate unfamiliar entity pairs. Independent events connect the new expression with one of the already experienced expressions. The new phrase is not a member of the initial memory graph.

Arm families (fixed): CLEAN two corroborating links; SINGLE one corroborating link; CONFLICT one corroborating and one unrelated link; NOISY one misleading unrelated link followed by two correct links. Also include SAME-PAIR-UNRELATED distractors, where two distinct events about the same entities have different relations (no provenance link). These cases prevent naive 'same names means same relation' grouping.

### Comparators
1. Graph-OneShot: accept all phrase links after just one event, no provenance conflict policy.
2. Provisional-Graph: store evidence IDs, require >=2 independent supporting events and no conflicting relation component; otherwise abstain.
3. Char-ngram wrapper-tolerant memory: same provisional graph evidence rule, plus TF-IDF character ngrams from encountered templates to classify harmless wrappers, subject to margin threshold set before test. Compare to (2) and direct raw string TF-IDF.
4. E138 frozen neural encoder without new gradient steps: classify new phrases by similarity to known expression representations, to test if its pretraining already generalizes. Neural parameters remain immutable.

## Evaluation
Primary: exact new template on held-out pairs after staged evidence (CLEAN/SINGLE/CONFLICT/NOISY). Score coverage, correct accepted mappings, false registrations, abstentions, and state transitions. Separate counterfactual query in opposite participant orientation. Secondary: new wrappers around the new phrases with no new evidence and same tests, plus retention of all prior canonical known-expression mappings. Repeat synthetic case generation with independent RNG seeds 13901, 13902, 13903; include all 6 relations and both directions, equal cases, and report per-case results. No gradient-based training or hyperparameter tuning after results.

## Precommitted success criteria
For Provisional-Graph: CLEAN >=95% correct consolidated after 2 supports, SINGLE >=95% remains provisional, CONFLICT >=95% abstains, NOISY >=95% remains provisional until it has enough unconflicted evidence, zero old canonical mapping regressions. For wrapper generalization: char-ngram memory should beat exact-only on wrapper tests without increasing false accepted mapping beyond 5%; if not, wrapper invariance is not solved. Graph-OneShot and simple lexical methods are strong baselines; passing does NOT imply learned neural semantic generalization. Unknown forms without evidence must abstain.

## Scientific limits and exit decision
This is an algorithmic working-memory/consolidation prototype, not a trained adaptive neural pattern detector. It receives event provenance and entity placeholder normalization. It can acquire *association* from repeated observations but cannot demonstrate that two co-observed statements mean the same thing in unrestricted language. If a simple evidence graph achieves the milestone, that is an engineering result worth building, not a reason to invent a more complex neural model. After this one frozen experiment, close the research stage with a cross-experiment evidence ledger and concrete implementation milestones, regardless of pass/fail.