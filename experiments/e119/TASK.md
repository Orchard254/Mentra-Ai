# E119 task contract — Relationship learning and transfer into a second skill

**User intent:** Teach relationships such as `bird -> flies`, `fish -> swims`, and `knife -> cuts`, then demonstrate whether these relationships improve previously weak missing-word predictions without overwriting old skills.

## Methods and safety rails

1. Load the exact E118 frozen checkpoint lineage for each E106 surrogate seed 1301/1302/1303. Restore and fingerprint every prior module and its old predictions. The original E105 student checkpoint was never available: this remains a surrogate, not official Academy.
2. Train a NEW neural association memory on explicit `entity, relation, value` examples. Teach action and part relations for 60 entities, except eight held-out part edges. Freeze the memory head.
3. Train another small cue/operation neural classifier with output-word supervision in different prompt templates on 30 of the 52 fully taught entities. Freeze both new heads; judge on development and 14 entity identities not used in this prompt-learning phase (56 test sentences/split). All test relations *were taught* in step 2.
4. Compare direct relation lookup, standard TF-IDF cue classifier, a no-memory output classifier, and shuffled relation memories. Expose failures.
5. Additional compositional probe, designed **after initial results**: teach a new frozen alias->parent neural link head for 28 alias entities. Do not ever teach these aliases' part values. Examine whether the learner can chain alias->parent->previously learned part, with a programmed two-hop lookup. Compare to the obvious symbolic graph baseline.
6. **Do not promote or merge** unless independent blinded verification and original accepted Academy lineage become available.

## Expected limitations

- This study does not teach word meaning from unlabeled text; every fact and alias->parent link is supervised.
- A programmed lookup/chaining mechanism combines modules. Correct composition does not imply the architecture spontaneously learned to plan or reason.
- Repeated prompts are not independent word identities across three seeds.
- Some action/part facts are simplified for diagnostic consistency; not comprehensive encyclopedic statements.
- Neither old E118 sentence model nor prior E112 lexical representations are reused to derive these newly authored facts. They are kept frozen and regression-tested only.