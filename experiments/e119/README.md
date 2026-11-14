# Mentra E119 — frozen relationship learning and cross-task reuse

**Research-only.** Train a new relation store, freeze it, use it in a different task, and then compose a newly taught `is-a`/type link with a previously learned property. The original **E105 checkpoint was unavailable**; these weights descend from the separate E106 surrogate lineage, not an accepted Mentra Academy student.

## Examples

The E119 Stage-A neural relation memory learns **explicitly supervised** facts:

```csv
entity,relation,value
bird,action,flies
bird,part,wings
fish,action,swims
fish,part,fins
knife,action,cuts
knife,part,blade
```

E119 Stage-B, trained **after freezing the Stage-A memory**, learns to select whether a sentence is asking for the `action` or `part` relation and retrieves the frozen answer. It sees the right output string as training supervision but never updates the relationship store.

E119 Stage-C learns 28 new `alias -> parent` type links (e.g. `salmon -> fish`) and freezes this additional head. **No `salmon -> fins` training pair is ever provided**. Inference chains the learned alias link with the learned `fish,part,fins` fact. The chaining operation is hand-written. A direct symbolic lookup of the same supplied facts achieves identical results.

## Run saved checkpoints

From the complete extracted ZIP, in its `mentra_e119` directory:

```bash
python e119_predict.py --entity bird --relation action
python e119_predict.py --entity knife --relation action
python e119_predict.py --entity salmon --relation part
python e119_predict.py --entity sparrow --relation part
python e119_predict.py --entity owl --relation part
python e119_predict.py --entity otter --relation part
python -m pytest -q test_e119_relations.py
```

The last two requests safely abstain: `owl,part` was withheld; `otter` has no known entity or learned type link.

To retrain the reproducible E119 heads using local frozen parents:

```bash
python e119_relational_transfer.py
python e119_composition.py
```

Requirements: local trusted Python 3.13, PyTorch 2.10 CPU, scikit-learn 1.8, NumPy, pytest; no network, GPU, or paid services needed.

## Data and examination

- 60 entity identities, 2 relation types (`action`, `part`), 91 unique answer words.
- 112 explicitly taught entity/relation facts; 8 withheld part facts which remain unlearned and must abstain in the supported CLI.
- Stage B: 240 teaching prompts (30 entity identities), 32 development prompts (8 other identities), then 56 paraphrase + 56 new-cue prompts (14 **different** identities). Same split repeated across 3 seeds.
- Stage C: 28 additional alias/type links taught directly. No alias-to-part output labels given.

| Metric | E119 result (3 seeds unless noted) |
|---|---:|
| Taught relation facts recalled | **112/112 in each seed** |
| Unseen relation facts correctly guessed | **0/8 in each seed** |
| New prompt phrasings | **84/168 (50.0%)** |
| Novel contextual cues | **126/168 (75.0%)** |
| TF-IDF relation-cue baseline | **84/168** and **126/168** (tie) |
| Direct text-to-answer classifier, no relation store | **6/168** on each |
| Composition after explicit alias-to-parent training | **28/28 in each seed** |
| Permuted parent/relationship association controls | **0/28 in each seed** |
| Explicit symbolic two-hop graph | **28/28** (same as neural) |

Repeated scores across seeds use the same question texts, **not independent examinations**. The relationship memory is not an advantage over standard lookup or classifying templates. The 28 inferred part values are *new combinations of two taught edges*, not independently discovered world facts.

## Freeze/reproducibility

- Frozen previous modules total **241,621 parameters per seed**, including E118's context head. The old weights and saved sampled old answers stayed byte-identical before and after training.
- New E119 parameters per seed: relation memory **22,971**, cue head **2,306**, type-link head **2,509**; total **27,786**. Each new head is frozen before being used in the next stage.
- Local focused tests and archive hash verification in `TEST.log` and `CLEAN_VERIFY.log`; actual new head binaries and full frozen parent lineage are in the complete ZIP, not GitHub.
- GitHub Actions/full repository CI have **not** been verified because of the owner's exhausted credits. Do not merge/publish as an official skill.

See `RESEARCH_REPORT.md` for complete negative and positive results and controls. The `results/seed_*/report.json` files contain individual predictions.