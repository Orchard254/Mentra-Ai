# Mentra — intervention-grounded concept transfer V1

**2026-11-09. Prospective protocol to commit BEFORE evaluating seeds 9421–9425.**
Scope: additive CPU research on `research/concept-formation-v1-2026-11-09`. Frozen Foundation V1 protocol/gates remain untouched. The owner delegated further exploration of mechanisms for constructing and reusing knowledge.

## Hypothesis and why this is a harder test

Existing concept-graph experiments supply **named, correct Boolean features** to the learner. This experiment supplies only **26 noisy, unlabelled sensor channels** per environment; the correspondence to eight hidden binary factors is independently permuted and polarity-inverted across three rooms. The learner must infer a stable eight-property representation from intervention effects, learn a three-factor source concept with 80 teacher labels in room A, compose it with another discovered factor using 64 new labels in room B, then predict the target concept in room C **with no room-C concept labels**. A hidden 112-case test also uses feature configurations not seen in either label-learning stream. The teacher's hidden sensor map and label functions live in a separate study module never imported by the learner.

**Crucial identifiability assumption:** the same eight arbitrary *action identifiers* persist across rooms, and each action reliably changes exactly one binary factor from low to high. Those action effects are the stable grounding anchors. This DOES NOT discover feature identities without intervention, infer natural-language meaning, or infer arbitrary real-world causes.

## Locked design and resources

- 8 latent factors, 3 sensors per factor (24), plus 2 independent distractors; random unknown sensor order and positive/negative polarity independently in each room. Each sensor reading has independent 8% noise. Learner knows the number of actions, total sensors, and channel redundancy, but not the sensor maps or factors.
- Calibration in each room: **32 before/after transitions per action** (256 paired transitions per room; 768 main-study pairs across 3 rooms). Aggregate signed changes identify 3 channels per action using a fixed 0.55 minimum magnitude; reject ambiguous/overlapping effects. These observations have **no concept labels**.
- Five independently noisy sensor frames per object; majority over 15 aligned bits per abstract property. This was set after development demonstrated that three frames allowed occasional sensor errors that invalidated exact symbolic rules. The registered five-frame design is fixed before fresh replication.
- One hidden eight-bit universe (256 configurations), SHA-ranked disjoint split per seed: 80 room-A source-label cases; 64 room-B target-label cases; 112 room-C *unlabeled until evaluation* held-out cases. The true source relation is XOR of three hidden factors; the target relation is XOR of the learned source relation and a fourth factor. This is deliberately within the existing two-operand concept grammar, not an unrestricted concept discovery task.
- No neural training, optimizer or GPU. Source model: existing `EvolvingConcept` over inferred action properties; frozen via `FrozenSource`. New target: existing `ConceptGraph` searches raw properties and frozen source without the teacher revealing the correct pair; the target becomes `FrozenDerived`. Stored state is aggregates and derived formulas; **zero raw observation/example rows** saved by the learner.
- **Development only:** 9121–9123, already inspected. **Fresh prospective replication:** exactly **9421–9425**, none evaluated before this preregistration. All five outcomes must be retained; failed runs saved as failure rows and program exits nonzero. No seed, layout, sample, threshold or learning budget substitutions after inspecting fresh results.

## Fixed controls

1. **No new-room alignment:** use room-A sensor channel positions/polarities in room C (same concept models). Shows whether the discovered abstraction, not raw sensor locations, carries over.
2. **Wrong action identity:** independently recalibrate room C after intentionally cyclically permuting action IDs; otherwise identical sensing and concept models. Tests reliance on stable causal anchors (not a general OOD detector).
3. **No frozen concept:** target-only `StreamingConceptComposer` with max arity 4 and 64 room-B teacher labels; **abstention counts as zero coverage, never zero conditional accuracy**. Not a cumulative-cost-matched comparator.
4. **One channel/one frame:** same calibrator and concepts, but discard the 15-vote redundancy, using only one sensor channel. Tests noise resilience at equal concept-label cost, not equal sensor-read budget.
5. Frozen source integrity: snapshot digest and previous source predictions must remain unchanged after later learning. Independent room-C calibration snapshot must reload with identical predictions.

## Prespecified decision thresholds

Feasibility PASS requires **at least 4 of 5** seeds to achieve full **112/112** room-C held-out target accuracy **and coverage**; source retention also full on those seeds; neither no-alignment nor cyclic wrong-ID control may reach full 112/112 on any seed; pooled new-room grounded accuracy must exceed each of those controls by at least **15 absolute percentage points**. A separate measurement benefit requires single-channel accuracy to be lower than robust grounding on at least 4 seeds. Any failure or deviation must be reported without post hoc threshold changes. This is a criterion for **grounded synthetic transfer only**, *not* a general understanding breakthrough.

Costs per seed: 80 source +64 target = **144 concept teacher labels**; 768 main intervention pairs, plus 256 extra pairs for the wrong-ID control; 256 object configurations ×5 sensor frames ×26 sensors (this includes evaluation readings). Each room's grounder stores 8×26 signed counters + 8 sample counts +24 sensor/polarity mappings, no raw transitions. Report calibration observations and all controls separately. Prior knowledge cost MUST be included; scratch is right-censored if no supported definition.

## Source lock (SHA-256 before any fresh-seed run)

- `mentra/intervention_grounding.py`: `71d0ad2079369fd27fb5b89fec9e701a2c51f783c22c1b805b8f92dcaf8e6ce7`
- `mentra/intervention_grounding_study.py`: `3691efccde75a1d1db01b7260bbf391df4ee24f8728c0c14b3686a50a8a05bac`
- `tests/test_intervention_grounding.py`: `66bda9b6f604dca25aaed88f670f7792bc5efa5ac053fc4ff4c3b67d741e190a`
- `scripts/run_intervention_grounding_cpu.sh`: `90e4cb94963cfb2d9ffffe5994274cf3da4554395bbc59e9f6072d729a8869dd`

Isolated local grounding tests: **11/11 pass** on Python 3.13, standard library only. Three development seeds passed the target and source transfer but are **not** independent confirmations. Source code is intended to be committed and Git blob-verified before touching 9421–9425. Combined monolithic legacy suite exceeded the execution window; the separate earlier suites and this new suite must not be reported as a full-repository CI pass. No GitHub Actions execution planned.

## What success still cannot show

The prototype operates on teacher-specified action semantics with a fixed number of binary factors, known signal redundancy, synthetic independent sensor noise, and task outcomes explicitly chosen to match the concept grammar. Room-C inputs/labels are program-generated and not cryptographically sealed. Even perfect prospective results do **not** establish arbitrary feature discovery, natural language meaning, causal model sufficiency, cross-domain transfer, flexible operators, lifelong neural weight retention, or total-cost superiority.
