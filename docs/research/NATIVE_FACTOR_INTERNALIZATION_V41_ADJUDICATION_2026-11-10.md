# Mentra V41 — final prospective native factor-internalization adjudication

**2026-11-10. Verdict: BOUNDED_NATIVE_FACTOR_ACQUISITION_PASS; SIX_SKILL_16_STATE_INTERPOLATION_PASS; BRANCH_RETENTION_BY_ISOLATION_PASS; PRIOR_SOURCE_FORWARD_TRANSFER_NOT_DEMONSTRATED; SHARED_PLASTICITY_RETENTION_FAIL; CUMULATIVE_LEARNING_EFFICIENCY_NOT_MET; SEMANTIC_REWIRING_SAFETY_FAIL.** Keep Mentra PR #26 **draft/unmerged**. V40, Foundation V1 and all earlier experimental decisions remain unchanged.

## Provenance and experimental integrity

The preregistration, exact native-model source, executable V41 harness, scoped tests and development lock were committed to GitHub **before** reserved seeds 61201–61205 were evaluated. Original repository `mentra/model.py` Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`, new V41 native source `f80c17a8bc971a841eee040618ee906492041ceb`, V41 tests `abb5dee43a1cf958afe095376cec67269c7b7d82`, and prereg blob `e479c53070201e08b390a2b8b4b48629206d7e50` matched GitHub exactly before fresh. The development lock was committed at `99c81394eeef4942059bc1b45a18588a7a4ba5b6` and fetched back before the first fresh evaluation.

**Five preregistered fresh source seeds, eight fixed arms, 40/40 arm records, 240/240 task-stage slots.** No fresh seed was dropped, substituted, or rerun. Targeted local tests **15/15 PASS before and after fresh** on Python 3.13.5, PyTorch 2.10.0+cpu. A separate read-only evidence verifier checked per-seed arm sets, training budgets, source immutability, per-task readout outcomes, actual scored coverage, factor-recovery counts, support refusal and drift failures. The whole original repository CI was **not** executed; no Foundation gates, checkpoints, original model file, or earlier adjudications were modified.

Complete unedited per-seed fresh JSONs are held in the accompanying user evidence ZIP, **not falsely claimed to be full GitHub raw results**. Aggregate concatenated fresh JSON (ascending seed order) **SHA-256 `c2e358eaf44fb382d0cfcad71653b6df3d557529785f7c9e06a7a141739366dd`**. Per-seed SHA-256 values are recorded in the compact GitHub summary, the evidence manifest, and the standalone verifier.

## What was genuinely learned, and what was supplied

Unlike V40's symbolic graph factor maps, V41 obtains four numerical factor signals from **native Mentra Transformer hidden representations**. A 100-parameter head looks at four *researcher-designated* token positions (voice, verb, polarity, tense). Given 512 action-ID-supervised transition triples with two repeated actions per original state, the neural loss encourages one assigned channel to toggle, other channels to remain invariant, and state values to be binary. On the primary arm, native model learning updates the **192 eligible values in eight token-embedding rows** plus the 100 factor-head parameters; other native trunk and embedding rows remain frozen. No direct true factor bits or target-law labels are used in this stage.

The teacher still supplies stable intervention identities and binary-action assumptions; native factor positions are **not discovered by the model**. Voice changes also reorder the two noun tokens, a noteworthy departure from strictly one-token interventions. The recovered factor signs are arbitrary global 0/1 orientations, and are aligned with true bits **only for evaluation**. The downstream learner uses an already designed complete 16-dimensional polynomial basis of interactions up to order four and receives **all 16 binary factor combinations** with 16 current-task teacher labels per skill. This is **finite-state supervised compositional interpolation**, not discovery of the operator grammar, generalization to missing factor configurations, unrestricted concept creation, or natural-language comprehension.

## Five fresh native-model initialization seeds

Each task total covers five seeds ×128 held-out *new ordered noun pairs*. Main scores refer to the **five new tasks after the separate old AGENT source**; full-chain success additionally requires all six readout laws to meet >=95% heldout.

| Arm | Correct on new five /3,200 | Covered new predictions /3,200 | All six mastered seeds | Old-source correct lost |
|---|---:|---:|---:|---:|
| **Separate native factor branch (primary)** | **3,200** | **3,200** | **5/5** | **0** |
| Selective sparse update to old native | 3,200 | 3,200 | 5/5 | **263** |
| Frozen native, learn factor heads only | **839** | **1,280** | 0/5 | 0 |
| Full plastic native factor adaptation | 3,200 | 3,200 | 5/5 | **371** |
| Scrambled intervention ID control | 0 | **0** (abstained) | 0/5 | 0 |
| Native factor learner from scratch | **3,200** | **3,200** | **5/5** | N/A |
| Prior symbolic graph reference | 3,200 | 3,200 | 5/5 | 0 |
| Privileged true-factor oracle | 3,200 | 3,200 | 5/5 | 0 |

In the frozen-head-only arm, **18/30** stage slots abstained because sixteen distinct factor states could not be resolved; 839/1,280 is its **conditional accuracy on scored new-task inputs**, not 839/3,200 unconditional accuracy. In the scrambled-ID arm, **30/30** stage slots abstained; zero coverage must never be described as 0% scored accuracy.

Across five fresh seeds, each learned factor channel in the primary, sparse, plastic and scratch arms scored **640/640** on held-out states after choosing the better of two global sign orientations (an audit, not privileged learner input). Source AGENT models all qualified **128/128** before factor learning. The primary old source was retained byte-for-byte and kept 128/128 in every seed. Primary completed all six >=95% two-consecutive-checkpoint validation masteries for every seed. This meets the **4/5** preregistered native-factor and six-skill bounded acquisition criteria.

## Transfer and forgetting adjudication

**Old-source transfer benefit FAIL / NOT DEMONSTRATED:** same-budget *untrained* native initialization learned the same factors and all six rules at **5/5**. The primary model has no accuracy, mastered-chain, current-label or fixed optimizer-step advantage over the source-free scratch factor model. This is the decisive negative control. Do **not** call 5/5 a breakthrough in forward transfer from AGENT. Previous source weights are useful as a starting representation but were not shown to reduce marginal learning effort.

**Original-task retention succeeds only through a full native copy.** The primary branch holds onto the old 8,232-parameter Transformer and 624-parameter route, while learning a separate 8,232-parameter native factor branch. It avoids interference structurally, at a **total of 17,392 stored parameter values**, including 100 factor-head and 6×34 readout parameters. The native scratch factor model stores ~8,536 values but does not retain a previously mastered AGENT route. This is not a constant-capacity continuously plastic learner. Updating the source embedding rows in place forgot **263/640** prior correct answers; updating all shared native parameters forgot **371/640**. Both updates acquired the new factor skills, so the plasticity/retention conflict remains live.

## Query, optimizer, and cumulative cost ledger

Per seed, primary: **256 distinct old AGENT training examples**, 96 old validation labels, **200×32=6,400** old-source gradient presentations; **512 action-ID-labelled intervention triplets** (1,536 sensor-sequence views) plus **300×64=19,200** factor-loss minibatch presentations; **16 distinct teacher labels ×six task laws =96** plus **6×160×32=30,720** current-task minibatch presentations. Thus **56,320 total gradient presentations** and **256+512+96=864 distinct supervised labelled records**, excluding old validation and auxiliary diagnostic evaluation. The source-free native factor arm has **49,920 gradient presentations** and **608 distinct intervention/task-labelled records**. Each rule receives all 16 factor-state labels. No actual optimizer steps or marginal task labels were saved compared with that native scratch control.

The model's `Embedding(32,24)` full tensor is an optimizer slot even though sparse gradients are zeroed for 24 of the 32 embedding rows; **192 effective existing embedding values** and **100 new head weights** may update in factor pretraining. Six per-skill readouts require a further **204** parameters. The 512 intervention IDs are supervised signals, not unlabeled sensor experience. CPU times are local and not a general hardware benchmark.

## Honest safety negatives

- An unseen token value **31** in the verb-factor slot was rejected in **5/5** primary fresh runs before readout, despite being numerically inside the original native vocabulary. This is a precomputed support whitelist, not genuine open-world uncertainty understanding.
- Silently reversing the *meaning* of already-known polarity tokens 4/5 at evaluation remained undetectable: across NEGATION_SWITCH, TEMPORAL_XOR and COMPOSED_XOR, **0/1,920 affected answers correct, 1,920 potential confident errors**. This is a **hard semantic-drift failure**, consistent with V40. Mere token familiarity does not establish meaning; external trusted re-grounding evidence is necessary.
- Action IDs are stable and known, interventions are reliable, factor positions and number are supplied, parity interaction features are engineered, and all possible four-bit factor states are supervised. No sealed benchmark or actual user language is tested.

## Decision and next hypothesis

**Accept narrowly:** A four-head neural module drawing on the native Mentra Transformer can learn stable factor bits from action-labelled transitions in this toy world; it can support a six-task finite-state supervised composition chain using a pre-engineered complete Boolean basis. Preserve the strong wrong-ID and frozen-representation negative controls and the independent fresh-seed replication.

**Reject broader claims:** Previous AGENT pretraining did **not** reduce acquisition cost versus matched untrained native factors, updating shared weights still forgot prior skills, cumulative label/gradient cost did not improve, and token-meaning drift remains unsafe. **No V41 lifelong-learning or open-world language breakthrough is claimed.**

**V42 question:** remove researcher-known factor positions or explicit action identities, and introduce **held-out factor configurations** and/or a rule family with meaningful structural inductive bias rather than supplying a complete Boolean truth-table basis. Test representation re-grounding after drift with *new truthful action evidence*, report all costs, and seek a replay-free shared-parameter retention mechanism that does not duplicate the full native base. Preregister fresh seeds separately; no V42 result is claimed.
