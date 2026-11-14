# Mentra E120 — A neural learner for combining two frozen relationships

**Research-only. Not a merged feature or a qualified Mentra Academy skill.** This experiment continues the saved **E119 surrogate lineages**; the authentic E105 original checkpoint is not available.

E119 taught `salmon → fish` and `fish → fins`, then **programmed** the graph join in code. E120 takes away that fixed inference join. It trains a new neural row-scoring module from final output values, while every E119 and earlier neural skill stays frozen.

## Try the saved model

Extract the full downloadable archive and run from its `mentra_e120` directory:

```bash
python e120_predict.py salmon part --seed 1301
python e120_predict.py salmon action --seed 1301
python e120_predict.py sparrow part --seed 1301
python e120_predict.py scalpel part --seed 1301
```

The corresponding learned outputs are `fins`, `swims`, `wings`, and `blade`. The input source is the same **previously taught** E119 type/relationship memory.

To see whether the new neural composer *reads the fact table* instead of memorizing an answer, use a controlled counterfactual that replaces **one retrieved fact value**:

```bash
python e120_predict.py salmon part --seed 1301 \
  --replace-parent fish --replace-relation part --replace-value feathers
```

This deliberately false experimental fact makes the system output `feathers`. **This is not a real-world claim about salmon.** It demonstrates dynamically following the supplied relationship rather than using a cached `salmon → fins` lookup.

Run evaluation/tests:

```bash
python -m pytest -q test_e120_learned_join.py
python e120_controls.py
python e120_learned_join.py --steps 650
```

Python 3.13, PyTorch 2.10 CPU, NumPy, scikit-learn and pytest are needed. No paid API or GPU.

## Learning setup

- **Frozen prior:** E106–E119 inherited experimental model lineage (269,407 previously trained parameters per seed, counting E119's three new heads); E120 reads E119's type and relational weights without changing any old weights.
- **New learner:** 18,385-parameter neural row scorer per seed. No coded join in `LearnedJoin.forward()`.
- **Structured input:** 48D E119 alias→parent representation; requested relation type; a shuffled list of parent-key vectors, relation types, and value identities retrieved from E119. Synthetic counterfactual cases shuffle the candidate output values while keeping keys/relations the same.
- **Supervision:** the final expected output string (represented as an ID) only; the scorer is not directly taught the winning row/index. Target construction does use a known programmatic join to generate examples.
- **Training:** nine alias identities from eight parent categories; 650 AdamW updates on 6/10/16 candidate-row tables. Dev parent categories are separate. Test involves **26 candidate rows**, more than seen during training.
- **Evaluation:** two disjoint groups: eight *held-out alias identities* from known train parent categories; and six aliases of three *entirely held-out parent categories* (knife, snake, turtle), with 20 independent table reshuffles per alias and each of two requested relations. All of these words and facts were already present in E119's frozen memory; they are not new to Mentra as a whole.

## Results (three E119 source model seeds; synthetic repeated probes)

| Evaluation | Learned composer | Cosine parent-only (no relation filter) | Symbolic exact join |
|---|---:|---:|---:|
| Previously taught alias families, original fact table | 648/648 | 330/648 | 648/648 |
| Previously taught alias families, rewired facts | 648/648 | 334/648 | 648/648 |
| **Held-out alias identities, rewired facts** | **960/960** | 501/960 | 960/960 |
| **Held-out parent families, original facts** | **720/720** | 358/720 | 720/720 |
| **Held-out parent families, rewired facts** | **720/720** | 377/720 | 720/720 |

Post-hoc controls on a longer 1,440-case unseen-parent, rewired-table battery: **trained 1,440/1,440; untrained scorer 156/1,440; zero query 46/1,440; wrong requested relation 23/1,440; mismatched parent keys 127/1,440; old fixed-table lookup 51/1,440; perfect explicit symbolic join 1,440/1,440.** The zero-query etc controls were developed after seeing initial results and are not independently preregistered.

These denominators count repeated synthetic variations across the **same small set of 28 prior E119 aliases and 13 parent labels**, not thousands of independent newly discovered facts.

## What we can conclude

The learned neural scorer learned to bind the correct parent key **and requested relation** to a changing value in a structured table. Held-out composer-training aliases/parents and value-swapping tests support a reusable within-vocabulary selection operation. Previously trained neural heads are unchanged.

This **does not** show autonomous discovery of logic: the architecture was supplied comparison features, the answer labels were programmatically generated from a two-hop rule, the earlier modules already know all tested concepts, and explicit symbolic matching is still 100% accurate with no learning. It does not establish catastrophic-forgetting resolution, three-hop composition, unseen semantic facts, or generalization to new graph schemas.

See `RESEARCH_REPORT.md` and `results/{summary.json,ablations.json,seed_*/report.json}` for full measurements and errors.