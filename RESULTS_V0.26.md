# Mentra V0.26 — Is missing `was not` exposure a major cause of passive-negation failure?

**Status (2026-11-04): Completed two-seed CPU exploratory study; independent rerun reproduced all non-timing fields exactly. No final test, checkpoint selection, saved model weights, or model promotion. Official release remains V0.3.**

## Motivation and hypothesis

V0.25's student was correct on the `Negated?` question for familiar active negatives but **0/48** for untrained passive negatives (`Y was not hit by X`). The target string `was not` had never appeared in new-task training, so the failure might be explained by absent local-phrase coverage rather than (or in addition to) missing abstract voice × negation composition.

V0.26 tests one narrow *intervention*: in matched auxiliary negation minibatches, substitute `was not` for `did not`, **without ever training on the full target** `{patient} was not {verb} by {agent}.`. The prediction was that seeing `was not` in shorter, omitted-agent clauses could improve `Negated?` accuracy in the longer passive-negative target. This is a post-hoc explanatory test on an already exposed research family, **not** an independent generalization benchmark.

## Protocol and integrity

- [Frozen protocol](BENCHMARK_V0.26_LEXICAL_BRIDGE_PROTOCOL.json) committed before any training. Self-hash (canonical JSON): `af930bb62e37c7ffb8433f9a2530836c0b43367e1834df874068df88fc170705`.
- [Exact code](mentra/lexical_bridge_v026.py), SHA-256 `d390fb0966be62ffd963079f684aa4200117b3fe87ced418b91cd5927fe5ff37`, also committed before training; local/frozen protocol verification passed.
- Historical verified research source: `checkpoints/seed1012/mentra-v0.10-contrastive.pt`, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`. **Same checkpoint** for seeds 2601 and 2602.
- Two arms per seed, 160 updates each, AdamW 0.0001, batch size 16, clipping norm 1, two CPU threads: **640 total updates**. Every arm received 96 identical baseline new-task QA minibatches, 40 identical old-skill replay minibatches, and 24 auxiliary `Negated?` minibatches at identical training positions. The auxiliary rows differed by the word `did` versus `was`, both with answer `yes`.
- The `did_not_control` arm saw auxiliary `X did not hit.`; the `was_not_bridge` arm saw auxiliary `X was not hit.`; **neither** arm saw `Y was not hit by X.` in training. New-task actors/verbs and the held-out semantic pairs match V0.25's synthetic setup; all held-out combinations are absent from both arms' new-task training.
- Measure all-four exact answers and individual roles on 16 training and 24 held-out sentence events for each of four surface constructions. Also retain tiny earlier-order, QA, and copying sentinels. Fixed-step evaluation only, no selection from held-out scores.

## Main held-out result: same target form, two seeds pooled

| Metric on passive-negative sentences | Did-not control | Was-not bridge |
|---|---:|---:|
| Correct `Negated?` | **0/48** | **46/48** |
| Correct agent | 12/48 | 16/48 |
| Correct patient | 16/48 | 15/48 |
| Correct action | 38/48 | 28/48 |
| **All four answers correct** | **0/48** | **1/48** |

The bridge improvement on polarity reproduced separately: **22/24** for seed 2601 and **24/24** for seed 2602, versus **0/24** in both controls. Training-format positive/negative polarity remains an important check: the bridge did **not** improve the ability to answer all four semantic roles jointly.

## Side effects and limits

The improvement was **not** a clean general benefit. On the held-out *positive passive* form, correct `Negated?` answers fell from **48/48** in the control to **33/48** with the bridge. In passive negatives, `Action?` fell from **38/48** to **28/48**. The full-sentence improvement of 1/48 is essentially negligible; agent and patient extraction remain severely unreliable.

The source's old-order `last_action` sentinel was 4/8. **Both arms fell to 0/8 in both seeds**, indicating serious old-skill regression at this tiny sentinel level. Copying remained 12/12; earlier QA `Action?` was already 0/8 at source. These are limited sentinels, **not** a valid full retention gate. No checkpoint qualifies for promotion.

A critical identification caveat: the auxiliary clauses are **not semantic twins**. `X did not hit.` and `X was not hit.` differ in implicit agency and syntax, in addition to the `did`/`was` surface distinction. The outcome therefore supports the usefulness of local `was not` exposure for this training setup; it **does not prove** that lack of two-word coverage alone caused the earlier failure, or that the learner has acquired compositional negation semantics. The test also reuses V0.25's exposed evaluation family and shared initialization. It supports a diagnostic conclusion only.

## Reproduction and CPU efficiency

```bash
python -m pytest -q tests/test_lexical_bridge_v026.py tests/test_semantic_factors_v025.py
python -m mentra.lexical_bridge_v026 --protocol BENCHMARK_V0.26_LEXICAL_BRIDGE_PROTOCOL.json --output benchmarks/v0.26_lexical_bridge.json
```

All **8 targeted tests passed**. A separate execution into `benchmarks/v0.26_lexical_bridge_reproduction.json` reproduced every non-timing output field **exactly**. The first CPU run took 17.775 seconds for four arms. Only the original measured report is committed to GitHub; the redundant identical reproduction report need not be archived. Source checkpoint hash was unchanged.

## Decision and next efficient gate

**Close the narrow phrase-coverage hypothesis as strongly supported under this synthetic setting, not proven universally.** The post-bridge residual bottleneck is *joint role binding* (agent/patient/action/polarity), with evidence of interference and old-order forgetting. Do **not** add a larger model, longer training, a new architecture, or more phrase augmentation automatically.

A justified next experiment should focus on **role-binding controls**: counterfactual role swaps, new names with matched phrase coverage, a matched parser/rule baseline, explicit slot-target supervision versus direct question-answer supervision, and full older-skill retention. To claim independent transfer, pre-freeze genuinely new sentence families, initializations and final splits, rather than reuse these now-exposed forms.
