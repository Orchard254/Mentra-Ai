# Mentra V44 — exact native QKV LoRA factor-transfer adjudication

**2026-11-10. Final verdict: CORRECTED_INVOLUTION_INVARIANT_PASS; NATIVE_LO_RANK_FORWARD_TRANSFER_FAIL; ALL_SOURCE_QUALIFICATION_FAIL; RETENTION_BY_ROUTING_PASS_ONLY; SCRATCH_COMPARISON_NEGATIVE_FOR_PRETRAINING.** Existing PR #26 stays **draft and unmerged**, and Foundation V1 plus V0.45–V43 frozen verdicts remain untouched.

## Important bug revealed in prior protocols

A test found V40's verb transition `v -> (v+1) mod 4` was **not** an involution. V41–V43 reused this transition while minimizing a loss that assumes the state is restored after applying the *same* action twice. This is a **known data-objective inconsistency** in those earlier protocols, not a retrospective permission to rewrite previously scored results. V44 alone changes the verb action to `v XOR 1` so that all four intervention types restore in two steps. A second pre-fresh test repaired rank-dependent head initialization so rank-0 and rank-4 predict identically before the low-rank delta begins training. Both corrections were documented in V44 preregistration, and **all 15 focused tests passed before fresh**.

## Evidence and exact provenance

Preregistration, exact experiment code and focused tests were committed to GitHub before the reserved fresh seeds. The original `mentra/model.py` blob SHA-1 is `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`; V44 code blob `c925c7f6c1eaaf6111822c2f9332a5f117693fab`; V44 tests blob `d3f20199200c2e7fb4bfdf171f50f657d9f6484e`; prereg blob `f8ba57b70174fc566a6e4b9c9ec8a6209d43a506`. All four were remotely fetched and matched the locally tested files **before** fresh. No reserved seed was examined for tuning or substituted.

The exact five reserved seeds `63401–63405` completed; 20/20 model-arm runs and 120/120 rule-stage records. **15/15 post-fresh focused tests PASS** (Python 3.13.5, PyTorch 2.10.0+cpu). A separate local, read-only verifier checked the five seed IDs, arm names, 200 source steps×32, 300 intervention steps×64, source retention, truth/coverage totals, intervention restoration for all 512 action-ID-labelled triples per seed, 6 stage records per arm and aggregate consistency. No original whole-repository CI pass is claimed. Full raw fresh JSON SHA-256: `15baccf2ace88e081c14302ca2d450ac0ee9a794bfbf0150105a3b89186ef766`.

## Five-seed results

Six task stages in each arm, five **new** stages scored per seed (5×5×128 =3,200 potential new answers). Partial coverage must be distinguished from accuracy among answered.

| Arm | Full chains mastered | Correct / answered / possible new |
|---|---:|---:|
| Pretrained native base + rank-4 QKV LoRA | **0/5** | **314/384/3,200** |
| Same pretrained base, rank-0/head-only | 0/5 | **774/896/3,200** |
| Untrained native base + matched rank-4 LoRA | **2/5** | **2,698/2,944/3,200** |
| Pretrained rank-4, intervention action IDs scrambled | 0/5 | **204/256/3,200** |

**Pretrained rank-4 covered only 384/3,200 (12%)**—uncovered entries were abstentions, not all wrong answers. Scratch rank-4 covered 2,944/3,200 (92%), with two fully mastered chains. That is evidence of negative forward transfer for this toy architecture, adaptation placement and fixed training budget; it does not establish that LoRA generally fails on larger models or other objectives.

The source AGENT baseline had perfect heldout test scores in all seeds (**128/128 each**), but source validation-only qualification required both >=92/96 validation correct and a two-checkpoint stable-mastery streak. Seed **63403** ended with 96/96 validation and 128/128 test correct yet **did not acquire the required two-checkpoint mastery within 200 steps**, making only **4/5 sources qualified**. This violates the preregistered all-five source gate. **Crucial procedural caveat:** the V44 harness calculated and reported the qualification flag but still trained each diagnostic factor arm on that seed; V44 therefore did not demonstrate an *enforced* fail-closed refusal as V43 did. No production reuse eligibility should be inferred from V44.

The old base and AGENT route were bytewise unchanged for every arm, and every initially correct AGENT heldout answer remained correct. This is **structural retention**, because the factor-mode LoRA is never enabled for the old route. It does **not** show a shared model can update the same route without forgetting. Factor adaptation uses original frozen native token embeddings, native self-attention and MLP hidden states; the low-rank update changes only the factor-query QKV matrix, with no new learnable token embeddings or direct raw-token bypass.

## Costs, limitations and research decision

The source stage costs **200×32=6,400 old supervised gradient presentations** from 256 unique source training examples per seed. Each factor arm costs **300×64=19,200 intervention-ID-labelled gradient presentations** from **512 distinct transition records**, followed by at most **48 current-task teacher labels** across six external affine laws (8 per law); the law solver runs without neural optimizer steps. Rank-4 QKV LoRA + factor output has **512 trainable parameters**, head-only 128. The frozen original native base remains 8,232 parameters plus existing AGENT route (624), and the LoRA delta is 384 of the 512 new values. Source-trained transfer requires **500 cumulative optimizer steps and 25,600 gradient presentations** before task-law queries; scratch new-factor training requires **300 steps and 19,200 presentations**. Neither approach receives direct true factor-bit labels during intervention training, but both are given the **action identity** and binary-toggle assumptions.

The synthetic task-law evaluator still knows the five-rule template family and uses researcher-engineered affine GF(2) hypotheses; it has not learned an unrestricted concept grammar or natural language. The heldout test pairs are new noun pairs but do not withhold the intervention types. The exact same old source remains protected by routing, not orthogonal plasticity. The head-only and scrambled-control partial answers do not qualify as learned full chains. No total-label or optimizer-step economy relative to scratch was established.

**Decision:** reject the specific V44 QKV rank-4 native-transfer approach under this protocol. Keep the repaired intervention generator and paired scratch tests as permanent harness checks. Do **not** quietly increase rank or seed budget on reserved V44 seeds. The next research should examine whether the AGENT-pretrained representation *loses* native factor information at particular layers (input embedding vs attention output vs MLP output), and whether a supervised, verifiable auxiliary task or orthogonally constrained update can repair this with lower cumulative cost. Such V45 comparisons need their own fixed development/fresh seeds and a retention test that actually enables the updated shared representation on earlier tasks.

A separate publication note, `FRONTIER_METHODS_TO_MENTRA_V44_RESEARCH_2026-11-10.md`, maps publicly disclosed GPT-6 RL reasoning, DeepSeek-R1 verifiable outcome training, OPLoRA/JANUS-LoRA continual learning, and Meta-UCF adapter generation into falsifiable CPU experiments. These techniques are research inspirations, **not** undisclosed GPT-6 architecture or proven results on Mentra.
