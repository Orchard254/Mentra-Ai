# Mentra — Pattern Ledger v0.31

**Status: Evidence inventory, not a declaration of broad mastery.** Updated 2026-11-04.

## Vocabulary and graduation

- **Pattern:** A recurring relationship or regularity that the student might represent (for example, an entity remaining the actor when a harmless phrase is placed in front of the sentence).
- **Skill:** An observable capability enabled by one or more patterns (for example, correctly answering `Who?`).
- **Observed / partial:** A behavior measured in limited, previously exposed, or distributionally narrow diagnostics. It does **not** establish pattern mastery.
- **Mastered:** A preregistered, meaningful performance threshold is reached on diverse training examples, fresh held-out recombinations, an untouched final test, and explicit robustness cases; earlier independently verified competencies remain intact after training. Include multiple optimizer seeds and, before broad promotion claims, independent initializations or checkpoint lineages. A single familiar-format perfect score is insufficient.

Do not count a record of an old lesson as evidence it was retained or mastered. Historical validation cases and every V0.31 probe below are exposed and should **never** be reused to select a new model.

## Current evidence (no known fully mastered general-purpose pattern)

| ID | Hypothesized pattern | Observable skill | Evidence | Status |
|---|---|---|---|---|
| P01 | Short familiar sentence contains a retrievable actor | Answer `Who?` | Official V0.3: 12/12 familiar, 7/12 with `Now `, 6/12 with `At dawn `; research V0.10: 12/12 familiar, 1/12 and 7/12 shifted | **Partial; no position invariance established** |
| P02 | Short familiar sentence contains a retrievable action phrase | Answer `Action?` | Official V0.3: 12/12 familiar, 6/12 and 6/12 shifted; research V0.10: 12/12 familiar, 10/12 and 10/12 shifted | **Partial; no surface-form invariance established** |
| P03 | Two-event sentence contains distinct ordered actor and action roles | Answer first/last actor and first/last action | On a 32-item/role historical validation diagnostic: official V0.3 **0/32 for all four roles**; research V0.10 **26/32**, **1/32**, **21/32**, **16/32** respectively | **Not mastered** |
| P04 | A short character string can be returned unchanged | Exact copying | Official V0.3 **0/24**; research V0.10 **24/24** on historical copying validation subset | **Observed only in research lineage; no official mastery** |
| P05 | In an active three-word synthetic event, the first entity acts | Answer `Agent?` | V0.28b post-training **24/24 exposed recombination validation** in both seeds; historical action-role retention gate failed | **Narrow training success; not mastered** |
| P06 | Known facts combine across roles, voice and negation | Answer all four facts in unfamiliar combinations | V0.25–V0.27: extremely weak complete-sentence success; V0.26 phrase bridge improved a single negation question but not complete relationships | **Not mastered** |

**Checkpoint distinction matters.** The official deployable student remains **V0.3**. V0.10 and later V0.17–V0.30 results are research findings, not additive capabilities installed in V0.3. Never combine best scores across those checkpoints into one competency claim.

## V0.31 source-only audit

- Reproducible experiment: `mentra/pattern_inventory_v031.py`
- Frozen protocol: `BENCHMARK_V0.31_PATTERN_INVENTORY_PROTOCOL.json`
- Raw output: `benchmarks/v0.31_pattern_inventory.json`
- Verified official checkpoint SHA-256: `a9c834e4b8a7bbb593f51e086eb860b8f9dba5e5caa819732c05f0786062438f`
- Verified research source SHA-256: `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`
- Two runs reproduced all metrics exactly. Three targeted tests passed. **No weights trained, written, selected, promoted, or evaluated on sealed independent final sets.**

### Interpretation limits

The 12-item original QA validation set was used in early checkpoint selection and is *not* independent. The `Now ` and `At dawn ` probes introduce a leading-position shift but can also introduce less natural surface wording; they do not isolate a single causal mechanism. The historical two-event diagnostic comes from the V0.9 validation family; although the indices differ from V0.30's expanded diagnostic, the family is not a new blind test. The 24 copying items are held-out from training in the historical V0.5 split, but are now exposed to research. The two checkpoint lineages are related, not independently initialized replications.

## Next single-pattern lesson (proposal, NOT run)

**P01-a: Recover the actor across a modest set of grammatical leading time phrases.** Start from **official V0.3** and use a new, frozen sentence set with grammatical prefixes, entity swaps and novel recombinations. Teaching is limited to actor extraction; continue rehearsing official V0.3's independently demonstrated `Action?` skill and simple-language behavior. Do not train patient, voice, polarity, record serialization, or autonomous question generation concurrently.

Pass a separately frozen fresh validation gate and only then open an independent final once. Require a strong **per-form** score (not just overall accuracy), counterfactual swaps, unseen names/phrases, and action/language retention relative to the official source. Do not reuse any V0.31 question as a model-selection target. If the gate fails, record which dimension failed, redesign the next *training-only* lesson and preserve the independent test.

Only after P01-a demonstrates durable generalization should we consider P02 and then interactions of P01+P02. This allows patterns to accumulate and produce skills rather than replacing one another.
