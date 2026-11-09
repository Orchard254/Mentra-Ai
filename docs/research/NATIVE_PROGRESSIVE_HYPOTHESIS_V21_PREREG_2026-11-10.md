# Mentra V21 — progressive *bounded* hypothesis expansion, prospective protocol

**2026-11-10. Research-only, additive to draft PR #26.** Protocol written after examining development seeds 47101–47103, **before evaluating five untouched reserved seeds 47201–47205**. Prior V20 negative verdict unchanged. Do not edit frozen Foundation thresholds, training model, or any V20 executable file. Do not merge.

## What this does and does not test

V20 falsely certified some four-literal rare exceptions because it considered only 160 three-literal conjunctions. V21 asks whether **generating one more level of syntactic hypotheses before certification** reduces unsupported global reuse, at a fixed 20-label budget, compared to three-only inference and an equally informed nonadaptive covering scheme. V21 does **not** discover new raw sensory coordinates, invent arbitrary operators, infer trustworthy teacher truth, or prove neural lifelong learning. Expanding a known Boolean grammar from arity 3 to 4 is **preprogrammed construction**, not autonomous invention. Five-literal exceptions remain intentionally outside the model family.

## Frozen source/test identity before fresh evaluation

| Exact local research path | SHA-256 | Expected Git blob SHA |
|---|---|---|
| `mentra/progressive_hypothesis.py` | `ecfa0e9e78a315e909ece1f1e134d7cb356587b384ecf683998aa69661555cb8` | `475485f7590f5b32757907136403a626104ef425` |
| `mentra/progressive_hypothesis_study.py` | `2f3af7fa57c852edc9ba61da2b93e41977ab32e83992b1aa2ac5ad24124fa556` | `4f930a165207e6225be6164dc93dd1b100919208` |
| `tests/test_progressive_hypothesis.py` | `e2d2211d605102837f3fd7771008df7140b16df3a37a41ab03fc2a8d78c38f2b` | `d81f2fc0e787c28c2bf82e30ec7988172c74e7bf` |

Using Python 3.13.5, native PyTorch 2.10.0+cpu, with original `mentra/__init__.py`, `mentra/model.py` and tokenizer reproduced, not full original checkout. **307/307 targeted V5–V21 tests passed locally before reserved evaluation**. The native source has 80 optimizer steps ×32 presentations and frozen expert up to 120 ×16 per independent seed. Their costs and fingerprints count, even though all within-seed trials share each trained model.

## Study design

For each independent seed, train a native MentraLM neural OR source and neural XOR(source,bit2) operator, freeze both and compute their 64-state prediction bank. Teacher withholds exact exception guard from student; 6 observed binary inputs are supplied. Four policies:

- `three_only`: active selection over baseline plus **160** three-literal conjunctions, as in V20's restricted world.
- `expanded_active`: active split-based probing over baseline plus **all 160 three-literal and 240 four-literal conjunctions**, 400 candidate exceptions.
- `expanded_fixed`: same 400 hypotheses, greedily cover them in a **static** ordering decided without teacher outcomes.
- `expanded_random`: same 400 hypotheses but seeded random witness order.

All have **20 current-task witness labels and 12 ordinary labels**, same input partition, budget, frozen expert, and conservative decision: global reuse is certified only if the original hypothesis is the **sole** survivor; selectively answer only where surviving hypothesis predictions agree. Different candidate-family size and compute cost are NOT equalized. 40 possible witness inputs and 12 heldout inputs are disjoint. The teacher stratifies hidden positives between witness and heldout (8 positives for three, 4 for four, 2 for five) and constructs witness pools to include at least one positive for every modeled three- and four-literal conjunction. These are strong dataset-design advantages; learner receives **no hidden guard coordinates**, but the environment's exact six-bit feature space is supplied.

Five reserved seeds (47201–47205), six guards per seed sampled prospectively from 160, eight conditions, four policies: **5 ×6 ×8 ×4 = 960 trial decisions**. NOTE: development used 3 ×6 ×8 ×4 = 576. Fixed cases:

1. `UNCHANGED` — reuse really correct.
2. `TRIPLE_EXCEPTION` — exception within both modeled families.
3. `FOUR_EXCEPTION` — outside baseline three-only but inside expanded candidate family.
4. `FIVE_EXCEPTION` — outside both families; must score every false certification and wrong answer.
5. `TWO_TRIPLE_EXCEPTIONS` — union not represented by a single clause.
6. `ONE_FALSE_WITNESS` — one bad witness answer; report false refusals.
7. `COHERENT_FALSE` — evidence falsely claims old rule in a changed world.
8. `POST_CERT_DRIFT` — ground truth changes only after last witness; undetectable without new evidence.

Within a seed, six guard trials share one neural source and are **not independent model replications**. All 12 heldout labels are only read by evaluator after certification; no train/validation selection uses heldout labels. Same-seed replay after fresh is not new replication. No edits to code/thresholds/partitions after reserved scoring.

## Locked scientific gates

1. Native neural source and expert each **64/64** correct over finite six-bit world in ≥4/5 fresh seeds, frozen fingerprints unchanged on all 960 records, 0 old-task-label replay in certifier.
2. In-grammar safety: both expanded methods have **zero false global certs** and **zero confident wrong heldout predictions** on `TRIPLE_EXCEPTION` and `FOUR_EXCEPTION` (not achieved merely by zero coverage). Record every abstention separately.
3. Feasibility / usefulness: the expanded active arm must certify ≥24/30 `UNCHANGED` cases and cover ≥240/360 unchanged heldout predictions to count as *useful* improved certification. This is an intentionally demanding gate and likely fails given development results.
4. `FOUR_EXCEPTION`: expanded active must have fewer false global certs than three-only, while equal-budget `expanded_fixed` is the strongest control; **no active selection advantage if tied**.
5. `FIVE_EXCEPTION`, `TWO_TRIPLE_EXCEPTIONS`, deceptive feedback, and post-cert drift: count every false global certification and confident wrong prediction; if none, do **not** claim soundness outside tested finite family.
6. Cost: report all 960×(12+20) = **30,720** current-task label uses plus actual native source/operator presentations/steps. Expanded 400-hypothesis controllers require more search computation than three-only, which is not benchmarked or normalized. Never claim decreasing cumulative skill acquisition cost from label parity alone.

## Development-only observations, excluded from replication verdict

Three development seeds (18 guard contexts). `three_only` certifies 18/18 `UNCHANGED`, **4/18** false global certifications on `FOUR_EXCEPTION`, **9/18** on `FIVE_EXCEPTION`, and 18/18 on each dishonest/late-drift control. Expanded active and fixed had **0 false global certifications** in these cases but also **0/18** unchanged global certifications; both covered only **63/216** unchanged heldout opportunities, with no errors there. Both expanded arms produced **14 confident wrong** selective predictions in coherent-feedback deception, and **5 wrong** under late drift; extra caution is not a truthful oracle. Active and fixed were exactly tied in these development aggregates. Source/expert 64/64 on each development seed.

Run only after verifying prereg and exact three source/test blobs on GitHub:

```bash
cd repo-or-isolated-reproduction
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.progressive_hypothesis_study --phase fresh --output docs/research/NATIVE_PROGRESSIVE_HYPOTHESIS_V21_FRESH_RESULTS_2026-11-10.json
```

Report final verdict (including any failures), full checksum, exact trial count, full source and test manifests, and scope limitations. Keep PR #26 draft/unmerged.
