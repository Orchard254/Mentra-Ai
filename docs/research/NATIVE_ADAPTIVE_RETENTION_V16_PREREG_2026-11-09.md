# Mentra V16 — Native neural adaptive acquisition and retention (preregistration)

**2026-11-09.** Additive to open, draft, unmerged PR #26. Written after development seeds **33501–33503**, and **before** fresh seeds **33601–33605**. No alteration of Foundation V1 adjudications, V0.41/V0.45 outcomes, earlier research, old model/checkpoints, or any threshold. No merging. The exact three executable source/test blobs below were GitHub-verified before fresh evaluation.

## Question

Do rehearsal-free neural retention mechanisms with adaptive validation-based stopping enable five sequential skills in three families to be acquired more cheaply, without forgetting? The experiment uses the *actual* repository `MentraLM` PyTorch Transformer as the source representation, with a separate 626-parameter neural head; it does **not** demonstrate full-LM continual learning, natural-language semantics, open-ended concept discovery, or shared-backbone updates.

## Data, training and control arms

- Fixed architecture: native 8,232-parameter `MentraLM` (vocab32, context8, 1 layer, 2 heads, width24). Train source `OR(bit0,bit1)` for **80 AdamW steps ×32 =2,560 source supervised label presentations**, 48 of the 64 six-bit states, then freeze its weights and record a fingerprint. Features are its 24-D hidden vector, one learned source-probability channel and six raw bits. An identically initialized **untrained** backbone is retained as a zero-source-cost comparator.
- Fixed five skills: `xor_bit2`, `and_bit3`, `or_bit4`, `xor_bit5`, `and_bit2`. Each target skill trains on **20 unique labeled states**, selects stopping from **four distinct validation states**, and is tested after the full training procedure on **16 heldout states** disjoint from every skill's source, training and validation inputs. All learners receive explicit task identity. Across skills raw input states can overlap but **old skill labels and examples are never replayed**.
- All arms start from the *same initialized 626-parameter neural-head tensors*, with the same current-skill training RNG and maximal **160 optimizer steps per skill**, batch 16, AdamW learning rate 0.025 and **weight decay 0**. Every 10 steps check current train (20/20) and validation (4/4); **two consecutive full checkpoints** required to mark acquisition and stop early. Otherwise continue to cap and report right-censoring. Heldout scores are calculated only **after all training**, on post-stage model snapshots, and cannot influence training, tuning or early stopping.
- Five **fixed** methods: (1) `naive_shared`, sequentially plastic shared head; (2) `consolidated_shared`, frozen V15 diagonal output-sensitivity regularizer strength **0.05**, storing up to 1,252 anchor/importance scalars and performing 20 new-task sensitivity probes at each acquisition; (3) `gradient_mask`, dynamic top **20%** sensitivity-gradient masking, with a 1,252-entry score/mask allowance and 20 per-task probes (not true orthogonal gradient projection); (4) `fixed_partition`, fixed assignment of the single 16-unit head to the five skills, with disjoint task units and disabled global output bias, **no growing parameters**, but only 3–4 hidden units per task; (5) `random_backbone_partition`, the exact same fixed head and tasks but with untrained native backbone. This tests positive source feature reuse while accounting for extra source pretraining cost.
- All have a common maximal *head slot* budget and target-label cap, **not** identical realized CPU, intervention cost, computation, metadata, or total resources. Each pretrained arm pays the same separately counted source pretraining; scratch pays none. Report optimizer steps and label presentations (both stagewise and cumulative), 8,232×80 source parameter-update exposures, head parameter-update exposures, actual training wall times, sensitivity probes, and metadata slots. Treat 4-element repeated validation as a limitation. The 64-state frozen feature bank includes all unlabeled configurations (transductive setup), not new unseen dimensions.

## Prospective gates, all five fresh seeds

1. **Integrity/source:** >=4/5 sources achieve 16/16 on source heldout; source fingerprints unchanged; all five ordered skills from >=2 families attempted, no later optimizer uses earlier task labels; heldout not used for stopping, source training costs included.
2. **Relative shared retention:** `consolidated_shared` has strictly larger final sum of correct heldout answers over all five skills than `naive_shared` in >=4/5 paired seeds. Count ties and worse outcomes, losses of early tasks and performance on skill5.
3. **Fixed isolation:** `fixed_partition` retains exactly its at-acquisition answers for all earlier skills across later stages, in 5/5 seeds. Distinct **quality gate:** all five final skills >=15/16 in >=4/5 seeds. Parameter isolation itself is engineered, not learned forgetting resistance.
4. **Pretrained source transfer:** `fixed_partition` strictly beats `random_backbone_partition` in final heldout sum in >=4/5 seeds and uses fewer **target** optimizer steps in >=4/5. Account for its source training separately. Do not imply full compute/label cost advantage without paying source cost.
5. **Marginal skill acquisition:** `fixed_partition` skill5 requires strictly fewer updates than skill1 in >=4/5 seeds, **and report separately** whether each of the five stages strictly decreases in acquisition cost across the entire sequence in >=4/5. These tasks differ in intrinsic difficulty, so even a positive result is not demonstrated general decrease on matched-hardness skills. Any capped, unmastered stage is explicitly censored.
6. **Shared forgetting-free aspiration:** for **each** earlier skill, its final heldout score cannot fall more than 1/16 below score at acquisition; all five final skills must be >=15/16, in >=4/5 seeds, evaluated separately for the two shared heads. Improvement on aggregate accuracy alone fails this aspiration.
7. **Gradient masking:** report complete scores, costs and failure modes, but no predeclared superiority claim over consolidation based on inspected development data.

## Protocol locks and reproducibility

Local tests, before fresh: **223/223** isolated Python 3.13.5 / PyTorch 2.10.0+cpu tests (17 V16 + 206 V5–V15); two CPU threads. Original Mentra `model.py` blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`, unchanged. Full original repository CI and GitHub Actions not run.

| File | SHA-256 exact bytes | Git blob SHA-1 verified |
|---|---|---|
| `mentra/neural_adaptive_curriculum.py` | `fac183f71b69217682251edf39e39620d0b0e1aa684edef04759c090cc2f218e` | `a0fb582099bade9738d2238febcb40194650ec63` |
| `mentra/neural_adaptive_curriculum_study.py` | `08bf417d44b0ee453074e64a3cf3a5999028390560d4c775389d763ab259a987` | `cac5090934716faacced148514025ae80b59ed3a` |
| `tests/test_neural_adaptive_curriculum.py` | `13ef85a6120846a14fa4f42e3fc044321d75e2183141f943670dd3b9cfb29195` | `04b3917dd5d4d78f2ed8eb7000247b7ae96e2f5a` |

Development observations (excluded from fresh claim): three seeds; `fixed_partition` 226/240 final heldout correct and 1,750 target optimizer steps, versus `random_backbone_partition` 187/240 and 2,340 steps. The extra scratch comparator was **added before this preregistration**, not after seeing fresh results. Frozen-parameter protection and no-replay regression checks were tested with source code above.

**Reserved command, only after this preregistration is committed:**

```bash
cd /mnt/data/mentra_v16
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.neural_adaptive_curriculum_study --phase fresh --output docs/research/NATIVE_ADAPTIVE_RETENTION_V16_FRESH_RESULTS_2026-11-09.json
```

All 5 seeds, all 5 arms, all five stages must be reported, including negative outcomes, right-censored mastery, unequal realized costs and any unsafe/false improvement conclusions. **Never retune after fresh scoring.**
