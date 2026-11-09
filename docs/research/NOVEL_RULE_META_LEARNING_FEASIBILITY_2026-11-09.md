# Mentra: novel-rule / transferable-relationship feasibility
**2026-11-09. Prospective design only. NOT an approved experiment. ZERO learner training.**

## Exact research distinction

**Task-ID retention** is not the same as reusable representations; **selecting one of five known rules** is not the same as learning a new rule. The older Foundation V1 task-cued recurrence benchmark can be solved on current validation contexts by two-token transition lookup, and long T2 targets repeat in their visible prefix. Its frozen conclusions remain unchanged. This exploratory line creates separate tests; it does **not** alter `benchmarks/foundation_v1_thresholds.json`, a1/a2, protected checkpoints, the owner authorization gate, or the S01→S05 certification protocol.

### Ladder of rigor (all proposed; do not conflate)

1. **Task-cued original Foundation sequence**: solves continuations under `~digit`; cannot establish novel transition arithmetic solely from current T1/T2.
2. **Task-cued pair-query**: hides final input pair from current-skill training and demonstrations, but digit cue still tells model the rule; no new-rule discovery.
3. **Neutral-cue known-rule selection**: replaces digit with `~?`; six demonstrations identify the intended operation among the fixed *five* registered recurrence laws. New **global** ordered pair split (108 train, 16 selection, 20 public reserved) prevents a held-out query pair from being trained under **any** of the five operations, not just its current skill. All 1080 train and 160 selection prompts uniquely identify the source operation. **A fixed, untrained five-rule candidate enumerator solves all 160 selection rows**. Therefore this test is a useful task-inference control, not evidence of discovering an unseen operation.
4. **Neutral-cue NEW-law generalization**: `f_(u,v,c)(a,b)=(u*a+v*b+c) mod 12`. Hold out the entire ordered **coefficient pair (u,v)** across all 12 values of c, not merely input queries. Training shows only certain relationship types; development selection introduces unseen relationship types with no task-ID cue. All five original rule shapes are explicitly kept in training. This is the current strongest **static feasibility design**, but still synthetic, finite, and solvable by symbolic algebra without neural weights.
5. **Later**: independent real-text bridge, novel symbol remapping, and extension to previously unseen operation families under dedicated preregistration. None are presently implemented or certified.

## Proposed novel-law generator (pure standard library)

Implementation `mentra/affine_meta_probe_preflight.py`. It checks exact original Foundation model/protocol identity but defines its **own prospective** split and cases.

- Vocabulary `abcdefghijkl` represents mod-12 elements 0..11.
- Full rule family: 12 choices each for u,v,c, **1,728 distinct rules**.
- Pair-shape split ranked with frozen SHA-256 source string `MENTRA_AFFINE_META_RULE_PROBE_V1|coefficients|u|v`. Exclude the four distinct coefficient pairs underlying S02/S04/S06/S08/S10 from holdout and force them into training; 108 train coefficient pairs, 16 selection, 20 **public reserved**.
- For every coefficient pair, all 12 constants c belong to the **same** phase. This yields 1,296 training rules and 192 selection rules. A previously unseen u,v shape cannot appear with another c in train.
- Each rule yields four distinct non-anchor query pairs selected **without replacement** by a fixed hash ranking. This is important: an earlier independent check caught duplicates when queries were drawn separately for each replica. Current design verifies 0 duplicate prompts.
- Neutral prompt (no skill ID) uses three anchors. Schematic: `~?|aa>c|ba>d|ab>e|xy>`. True target is the label `(u*x+v*y+c)%12`; the displayed anchor targets vary by coefficients, and demonstration order is independently hash shuffled. All prompts use 21 token positions, fitting the existing 64-position model. Query operands are nonzero; query is never any of the three anchors.
- Exact inverse proof: f(0,0)=c; f(1,0)=u+c; f(0,1)=v+c. Hence `c=f(0,0)`, `u=(f(1,0)-c)%12`, `v=(f(0,1)-c)%12`. This works for **all 1,728 laws**, with no training.
- The symbolic basis oracle is **100%** on 5,184 train and 768 selection cases by construction. In an independently reproduced arithmetic check, the simple copy-last-demo baseline was **648/5184 (12.5%)** train and **96/768 (12.5%)** selection. The original five-rule library has **0** selection rules because its coefficient shapes were assigned to train.
- No full prompt collisions within or across train/selection; coefficient-pair phases are disjoint; 0 repeated query replicas; no row is evaluated from the 20 public reserved pairs. These are source-data proof properties, **not neural results**.

**Important seal caveat:** The hash-based `public_reserved` is *not* cryptographically secret. Its keys are derivable by any code reader. A valid terminal confirmation requires an independently generated private split seed/key held by a separate custodian and an immutable public commitment established before candidate/model selection. Do not call these reserved cases sealed, and do not use them in developmental decisions.

## Why this is more relevant to Mentra

The present source model has 254,592 trainable scalar slots. Frozen-base adapters can preserve skills by design but may only learn independent solutions. A more promising alternative worth comparing is a **shared learned operator extractor** that can read examples and infer a new relation *without rewriting previously mastered relationships*. In this meta-law format the input carries the evidence for the task, not the name of the task, so a shared learner must reuse some computation over symbols and demonstrations.

Nevertheless, accuracy alone is insufficient: an untrained symbolic program already solves the benchmark. Neural learning must show that **training on previous laws** causes measurable improvement versus a random base, an unrelated base with equal pretraining budget, independent specialists, and other simple shortcut/memorization baselines. Compute model costs fairly: first-stage meta-training, marginal updates for new laws, cumulative examples/steps and CPU/optimizer cost, adapter storage and inference routing. Read-only old-skill retention tests cannot enter new-skill gradient batches.

**Counterfactual test:** If a learned base is actually useful, freezing/replacing its relevant representations should change downstream sample efficiency or heldout-law accuracy. If it only matches the random/unrelated base, no source-specific transfer is established. Document interventions and controls before running; avoid diagnosing representations from accuracy alone.

## Honest gate sequence

**Now:** this pure-data feasibility only, no model/optimizer, no sealed data scored; independent arithmetic reproduction checked counts and query uniqueness. The branch adds source and unit tests, but repository source-identical tests have not run successfully in GitHub Actions. Two runs of the read-only static workflow failed **before any job steps** (e.g. run `42564866552` had `steps=[]`, logs returned `BlobNotFound`), so CI root cause is **unknown** and no tests are claimed as passed there.

**Before any optimizer step:** get an actual exact-checkout static test pass and GitHub Actions/runtime blocker diagnosis; choose one mechanism and preregister objective, optimizer, data streams, capacity, new-law and original skill retention splits, leak guards, independent seeds and cost gates; create genuinely hidden terminal cases; obtain *separate explicit owner authorization*. Do not edit or bypass `verify_authorization` on the Foundation V1 baseline.

**Only after authorization:** compare source-trained frozen features with random and unrelated frozen features at equal trainable slots, matched examples, genuine new-law heldout generalization and zero old-data rehearsal. Confirm primary Foundation V1 criteria and then a real-language bridge independently. A success on this prospective new-law data is **RULE_LEVEL_ONLY** and not automatic Foundation certification.

## Research bearings

- Beaulieu et al., *Learning to Continually Learn* (ANML, 2020), context-sensitive gating and plasticity: https://arxiv.org/abs/2002.09571
- Vicente-Sola et al., *From task-aware to task-agnostic parameter isolation for incremental learning* (2025), task-ID assumption and capacity/routing limitations: https://link.springer.com/article/10.1007/s11063-025-11792-4
- Hupkes et al., *A taxonomy and review of generalization research in NLP* (2023), separate heldout combinations from other extrapolation types: https://www.nature.com/articles/s42256-023-00729-y
- Uselis et al., *Compositional Generalization Requires Linear, Orthogonal Representations in Vision Embedding Models* (ICML 2026), geometry/representation hypotheses; relevance to Mentra is speculative and must be measured, not assumed: https://proceedings.mlr.press/v306/uselis26a.html

**No empirical learner results, trained checkpoints, or improved Mentra behavior are claimed in this note.**
