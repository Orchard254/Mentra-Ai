# E120 research report: Can a new learned head replace E119's programmed graph join?

**Date:** 2026-11-14. **Status:** exploratory research, draft PR only. **Primary outcome:** strong success on known structured relation composition and held-out composer-training identities, with decisive simpler symbolic baseline tie and critical architectural limitations.

## Checkpoint provenance

Actual saved model states: E119's `relationship_memory.pt` (22,971 parameters), `type_links.pt` (2,509 parameters) for each of E106-surrogate seeds 1301/1302/1303; earlier E119 cue model (2,306) and E118/E117/etc heads are inherited unchanged, not modified or required for this experiment's inference. Combined previous lineage: **269,407 frozen parameters per E119 source seed**. A new separate `LearnedJoin` has **18,385 trainable parameters**, then is frozen.

Only the new composer is optimized. Original checkpoint file SHA-256 values are saved, compared with original files after training, and model state fingerprints verified. The original E119 ancestor archive is included unchanged in the new package; the real E105 native student checkpoint is still unavailable. No Mentra Academy F3/F4 qualification asserted.

## Input construction and experiment validity

The first hop is already learned E119 `alias → parent` (softmax over 13 parents). The second-hop facts are already learned E119 `parent + relation → value`. For each episode, candidate rows pair frozen E119 parent-key vectors with either `action` or `part` and a candidate output identity. A new neural scoring network receives `query-parent vector`, `requested relation`, and an unordered set of candidate rows. It scores each candidate with a 2-layer MLP over concatenated query/key vectors, absolute differences and products, plus one-hot requested/row relation types; final output value probabilities sum the attention over rows that output that value.

**Architecture bias disclosure:** the handcrafted `|query-key|` and `query × key` inputs make matching comparatively easy. The network still learns how to weight them, and does not explicitly execute `parent-key equals query && relation matches request` in neural inference. The model is trained **only from correct final word identities**, not from supervised row indices. The correct output in teaching/test examples is generated using a known exact join. The world-state counterfactuals shuffle E119-predicted *values* among rows; these are deliberately synthetic, not factual claims.

### Splits

- **E120 train only:** 9 alias IDs from eight parent types: bee, bicycle, bird, broom, brush, car, dolphin, duck. For every type, one alternative alias withheld from composer-training.
- **E120 development:** five aliases from **fan and fish** parent types; used only to select checkpoint.
- **E120 held-out parent test:** six aliases from **knife, snake, turtle** parent types; none used as E120 training or dev query.
- **E120 held-out aliases:** one alias from each of the eight train parent types; these were absent from E120 teaching.
- All names, types, and one-hop associations were previously taught to the frozen E119 system. **No new-word or never-taught relation extrapolation.**
- Training table sizes: 6,10,16; dev:18; test:26 candidate rows. Each test alias gets 20 independent shuffles for both requested relations per parent seed, so aggregate counts are repeated observations on just 6 or 8 identities.

### Results across 3 source seeds

| Probe | New neural composer | Raw cosine parent-key selection without relation | Strong exact symbolic graph join |
|---|---:|---:|---:|
| Training families, no value rewiring | 648/648 | 330/648 | 648/648 |
| Training families, synthetic value rewiring | 648/648 | 334/648 | 648/648 |
| Unseen-to-composer alias identities + rewiring | **960/960** | 501/960 | **960/960** |
| Unseen-to-composer parent families, ordinary table | **720/720** | 358/720 | **720/720** |
| Unseen-to-composer parent families + rewiring | **720/720** | 377/720 | **720/720** |

The neural model selected the correct candidate **row**, not only the answer identity, in all 3,696 scored cases (see `summary.json`; duplicates permitted). Each seed got 240/240 on heldout parent and 320/320 on heldout alias. Perfect two-hop symbolic composition is the actual strongest feasible non-neural baseline and has identical accuracy. Total 3,696 evaluations across probe groups (648+648+960+720+720). They are *not* distinct factual knowledge items.

### Retrospective stress ablations, same 1,440 heldout-parent cases

| Intervention | Correct / 1,440 |
|---|---:|
| Trained E120, intact structured inputs | **1,440** |
| Explicit symbolic join | **1,440** |
| Cosine parent-only, ignoring requested relation | 716 |
| Random untrained scorer of same architecture | 156 |
| Query-vector removed | 46 |
| Requested relation reversed | 23 |
| Parent-key features mismatched among rows | 127 |
| Row relation labels reversed | 23 |
| Fixed prior parent/value lookup, ignores changed fact table | 51 |

The learner is demonstrably using both the input key and requested edge type; it is **not** just copying one fixed parent fact. But comparing vectors, reading candidate rows, and selecting a row is a heavily structured and bounded problem.

## Actual examples

Frozen E119 plus E120 learned composer: 
- `salmon + part → fins`, `salmon + action → swims`.
- `sparrow + part → wings`.
- `scalpel + part → blade`.
- Controlled counterfactual: replace `fish + part → fins` with `fish + part → feathers` **in the candidate table only**; the trained model outputs `salmon + part → feathers` without changing old weights. This is a synthetic experiment, not a corrected fact about fish.
- Unrecognized alias (e.g. `otter`) abstains because no frozen E119 first-hop link exists.

## Remaining limits

This demonstrates **learned associative matching with novel *combinations* of previously taught nodes and relations**, not newly discovered word meanings or general reasoning. The new neural component is not trained on completely unseen entities, relation types, three-hop chains or free-form instructions. Its input is already parsed into structured key/value relations, and the supervision comes from a programmatic join. A direct symbolic join does the same job perfectly and more transparently. The protocol, data and ablations are all researcher-authored and were not independently blinded. No evidence of reliable lifelong learning in an accepted Academy student because we are still using an E106 surrogate ancestry.

**Recommendation:** keep E119's symbolic join as operational reference; retain E120 only as research evidence of a trained within-vocabulary composition policy. Next gate would require dynamically introduced relation predicates, deeper chains, and unseen symbolic identities under an independently sealed exam, *without giving the learner a hand-built matcher at inference*.