# V48 development: content-conditioned factor extraction across mixed templates

**Verdict: strong random-feature and content-only scratch controls beat source-pretrained transfer. No Mentra original breakthrough.** The genuine V46/V47 native dependencies were reconstructed from previously hash-verified GitHub source bytes. The V48 code is a new exploratory readout, not part of the historical V46 locked protocol. This is **development-only** on three previously studied seeds 64701, 64702, 64703. Protected V46 seeds 64801–64805 and all earlier protected cohorts remained unopened.

## Question and preregistration boundary

V47's original four fixed factor locations worked only in the original token layout. The prior reversed-layout control demonstrated a localization mistake. V48 asks: can an input-content-conditioned reader handle *two layouts within the same training distribution* and a third permutation absent from factor training? Does it do so using source-pretrained native features more economically than a scratch or raw-token control? All V48 models are developed after observing V47's failures, so this is **not independent out-of-sample confirmation**.

The mixed layout uses the existing V47 `alternating` transform, determined by the original agent identity and stable under the supplied interventions; each training split contains both original and reversed token layouts. A 3rd rotation `(3,4,5,6,1,2)` of the six interior positions is used for a *test-only* evaluation; no action, graph/verifier, feature normalization, or factor-head gradient sees this rotation. The grammar, token IDs, candidate tasks, action IDs, and factor semantics remain supplied and unchanged.

## Reader arms and resource accounting

- **Content-only bag scratch:** learn 32×4 token-value embeddings + four biases (132 trainable scalars). Sum content evidence across all six interior tokens, which is intrinsically invariant to position permutations. *No native Transformer at all*.
- **Native content + random frozen features:** four channel-specific softmax gates on trainable token identity keys; pool frozen randomly initialized native token-level features, calibrated using unlabeled training-pool observations, then learn four channel readouts (228 trainable scalars). No native pretraining. This is a **random-feature readout control**, not a fully trained scratch Transformer.
- **Native content + pretrained frozen features:** identical 228-parameter gating/readout architecture, but use source-trained native Transformer. Charge 200 source optimizer steps (32 presentations each) and additional 382–412 unlabeled calibration sentences/seed, besides the exact same factor-training steps and graph pseudo-targets.

The new factor reader receives precisely V46's 512 action-labelled triplets and 512 same/different verifier bits. Each action triplet has three observed token states (before, after, restored). The same graph-induced orientations trained all arms; disconnected components are not silently assigned hidden labels. Factor heads trained for 5/10/20/50/100 updates in a diagnostic learning-curve grid, separately replayed from the same initialization per declared step budget, and an extra **posthoc** 200-update run. Each factor optimizer update draws 64 anchors per factor, or 256 anchor presentations per step. With 100 updates that is 25,600 presentations, **not 25,600 distinct teacher queries**. Downstream affine GF(2) task-fitting uses eight current-task labelled states for each of six tasks, including the original task (48 task labels/seed). Frozen original source AGENT accuracy is checked before/after; there is no old-example replay and no neural shared-weight update.

## Results (each condition: 3 development seeds, 1,920 possible new predictions)

| Condition | Content-only bag scratch | Frozen random-native content reader | Frozen pretrained-native content reader |
|---|---:|---:|---:|
| Two-layout mixed training and matched mixed test, 100 factor updates | **1,920 correct /1,920 answered; 3/3 complete chains** | **1,920/1,920; 3/3** | **955 correct /1,280 answered; 0/3** |
| Uniform reversed layout, 100 updates | **1,920/1,920; 3/3** | **1,920/1,920; 3/3** | **1,920/1,920; 3/3** |
| Train on mixed layouts, test unseen rotated layout, 100 updates | **1,920/1,920; 3/3** | **1,920/1,920; 3/3** | **688 correct /1,280 answered; 0/3** |
| Two-layout mixed training, 200 updates (posthoc) | **1,920/1,920; 3/3** | **1,920/1,920; 3/3** | **1,100 correct /1,152 answered; 0/3** |

Correct/answered is NOT correct/possible when coverage is partial. The pretrained reader fails multiple factors and abstains on some downstream skills rather than necessarily returning wrong predictions. This is not evidence of permanent information loss from the source representations; prior privileged linear probes found high readability from full token features.

## Matched learning curves on mixed layouts (correct / answered, out of 1,920 possible)

| Factor head steps | Content-only scratch | Random-native frozen feature | Pretrained-native frozen feature |
|---|---:|---:|---:|
| 5 | 0/0 | 174/256 | 0/0 |
| 10 | 180/256 | 541/640 | 0/0 |
| 20 | 662/768 | 1,108/1,280 | 0/0 |
| 50 | 1,822/1,920 | 1,866/1,920 | 248/256 |
| 100 | **1,920/1,920** | **1,920/1,920** | 955/1,280 |

At 200 steps the pretrained arm still fails all three chains; additional steps alone did not close the gap. The stronger scratch results are matched for teacher feedback and current factor updates; they **also avoid the 200-step source pretraining cost**. Content-only uses fewer trainable values and no native feature pass, making this synthetic test too easy to justify relying on a large pretrained network.

## Interpretation and limitations

1. A learnable **content-based bag of token IDs** can fully solve the template permutations here. This is a useful strong reference but not genuine syntactic or semantic generalization: each factor already corresponds to stable, distinctive token identities, and their order is irrelevant to factor state.
2. Soft content-gated, frozen **random** native features also work at 100 updates. Thus content selection can handle surface position changes without requiring source-pretrained weights.
3. The matched pretrained-native content reader fails mixed training and an unseen rotation, even though its fixed reversed-layout arm succeeds. This implicates source-pretraining feature conditioning and/or its interaction with learned attention; it does not prove which subcomponent causes the failure.
4. Every native model is frozen. Neither old-skill retention through shared plasticity nor dynamically inferred actions/unknown mechanisms are demonstrated. The downstream solver still has an engineered affine basis and eight task-specific labels per skill.
5. No independent fresh-seed generalization: the exact 64701–64703 cohort has been used repeatedly. Comparing dev variants is allowed, but not a sealed breakthrough claim. The archived V46 historical zero-coverage discrepancy persists under original Python3.12/PyTorch2.15 versus current Python3.13/PyTorch2.10.

**Next falsifiable gate:** move beyond position changes while *breaking the stable-token-ID shortcut*, e.g., multi-token relational cues and heldout compositional combinations. Require the same strong bag-of-token and frozen-random-feature references, plus equal paid label/compute budgets. Do not open protected seeds before protocol lock; do not merge research PR #26.

## Reproduction commands

```bash
python -m unittest discover -s tests -v
python -m scripts.benchmark_v48_content_transfer_dev --seeds 64701 64702 64703 --layouts alternating reversed --steps 100 --output artifacts/v48_mixed_reversed.json
python -m scripts.evaluate_v48_heldout_layout --seeds 64701 64702 64703 --steps 100 --output artifacts/v48_unseen_rotation.json
python -m scripts.benchmark_v48_content_transfer_dev --seeds 64701 64702 64703 --layouts alternating --steps 100 --checkpoints --output artifacts/v48_learning_curves.json
python -m scripts.benchmark_v48_content_transfer_dev --seeds 64701 64702 64703 --layouts alternating --steps 200 --output artifacts/v48_budget_200.json
```

The provided evidence bundle contains raw outputs, exact dependency code, SHA256 manifest and the logged 107-test suite. CPU timings vary; compare deterministic score fields when rerunning.
