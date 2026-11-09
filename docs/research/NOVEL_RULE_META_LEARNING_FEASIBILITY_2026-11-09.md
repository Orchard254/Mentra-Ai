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


## 2026-11-09 follow-on: executable shared inference reference and untrained neural arm

The separate research branch now has two **different** components. Their scientific meaning must remain distinct.

1. `mentra/shared_relation_inducer.py`: an actual, stateless **symbolic** in-context inducer. It infers `u,v,c` from any three modularly invertible, varying demonstration pairs using Cramer's rule over Z/12Z, rejects ambiguous or inconsistent inputs, and answers an unseen query. The episode generator selects demonstration positions independently of hidden coefficients and prevents public reserved query pairs from appearing in either demonstrations or queries. There are no stored per-rule weights or old-skill optimizer updates; this is *preservation by no weights* and an **analytic oracle**, not demonstrated neural continual learning. In an isolated local Python checkout of the **byte-identical two added files**, 11 source tests passed, exhausting all 1,728 laws in two demonstration contexts per law.
2. `mentra/relational_student.py`: a proposed, **untrained** shared neural alternative. One learned token embedding, per-example projection, permutation-equivariant self-attention over the 3–6 demonstration examples, mean pooling, and a query-conditioned decoder. No law labels, per-law adapters, skill router, retraining logic, or optimizer. Input demonstration rows are triples `[a,b,target]`, query is `[a,b]`; output is twelve symbol logits. This design is intentionally separate from the Foundation V1 254,592-parameter decoder. Its default **analytical parameter budget is 16,588** (`width=32`, `heads=4`, feedforward 64). Runtime constructor asserts actual param count, but this constructor and forward pass have **not** been run under the current no-model-experiment boundary. Its 4 static tests passed in the same local workspace.

Total: **15/15 new local symbolic/static tests passed** (not the old Foundation suite). Exact Git blob SHA matches were verified for each of the four new source/test files on GitHub. No optimizer, model training, model evaluation, or Foundation baseline executed. GitHub Actions previously failed before steps, so independent repo CI passing is **not** claimed.

A closely related pre-existing study is **He, Doshi, Das & Gromov, NeurIPS 2024, _Learning to grok: Emergence of in-context learning and skill composition in modular arithmetic tasks_**, https://proceedings.neurips.cc/paper_files/paper/2024/hash/17d60fef592086d1a5cb136f1946df59-Abstract-Conference.html . It studies held-out tasks of form `z=ax+by mod p` in GPT-style Transformers and reports that OOD generalization depends on pretraining task diversity, with at least two blocks in **their tested model family** and transient OOD phases for deeper models. This is an **external precedent, not a Mentra result**. Mentra's `mod 12` is composite, our laws include a constant c, and the new set-encoder architecture differs from their GPT; do not transfer their quantitative conclusions. Their report does justify preregistering the number and diversity of pretraining laws, measuring OOD curves over training, and monitoring premature loss of generalization.

The demonstration set representation follows the permutation-invariance motivation in Zaheer et al., _Deep Sets_ (NeurIPS 2017), https://papers.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html , and Lee et al., _Set Transformer_ (ICML 2019), https://proceedings.mlr.press/v97/lee19d.html . Our specific implementation is **not** their full architecture and has no measured predictive performance.

**Next gate:** actual separate approval for a neural *study* requires source-identical architecture-shape verification, no-gradient provenance guards, locked task-law and episode splits, a true external sealed terminal, and fair matched scratch/random/unrelated-base comparators. For a fair efficiency claim, include pretraining cost and actual optimizer steps, not just the 16,588 model slots. A perfect symbolic oracle is the upper reference but not a scratch-neural cost baseline. Old synthetic five-skill and real-language gates remain distinct and unchanged.


## 2026-11-09 follow-on: V2 law-neutral layouts and strict read-only tensor boundary

An exploratory V1 benchmark defect was identified **before neural training**: query pair selection and demonstration ordering in affine_meta_probe_preflight.py both depend on the hidden (u,v,c) coefficients. A neural student might use these input-layout correlations instead of inferring the rule from observed input-output relationships. The original file is preserved as an exploratory reference, but should not be treated as a leakage-safe neural test.

New additive V2 implementation:
- mentra/relation_study_v2.py: Geometry identifiers contain no law coefficients, target or phase. Every rule with a fixed geometry identifier and 3 or 6 demonstrations gets precisely the same demonstration input positions and query position. Only output values vary with the law.
- Split: 108 training, 16 development-selection, 20 publicly reserved coefficient pairs; all 12 constants of each pair stay within the same partition. This yields 10,368 candidate train cases and 1,536 selection cases (4 geometry layouts times two demo counts per coefficient triple). Geometry IDs g0/g1 are shared across partitions; h0/h1 appear only in selection, allowing distinct in-distribution and changed-layout analyses.
- Case.learner_payload returns only demonstrations, query and target. mentra/relation_study_v2_tensors.py reconstructs every case canonically, blocks forged labels, changed queries, unknown records and cross-phase cases, and supplies only demonstrations and queries to the neural model; reference targets are isolated from the forward inputs.
- require_training_authorization raises RELATION_STUDY_V2_TRAINING_NOT_AUTHORIZED regardless of caller-supplied values. No optimizer or training path exists in the V2 module.
- Publicly reserved keys are not a private terminal test. They have not been evaluated. A valid confirmatory protocol needs independently held private terminal keys and separate authorization.

**Exact-source local verification:** Python 3.13.5, torch 2.10.0+cpu, two threads. In the isolated mounted research workspace, python -m unittest discover -s tests -v returned 33/33 PASS in about 4.2 seconds. It is not a complete checkout or complete Foundation V1 test-suite claim. The four newly committed source/test files' Git blob SHA-1 values exactly matched the local tested bytes. No neural optimizer or training was run.

Next research gate: independent terminal custodian, approved paired seed protocol, comparison to random/unrelated representations and scratch, new-layout and new-law generalization as separate strata, old-skill retention without optimizer rehearsal, and full cumulative learning cost. Foundation V1 frozen owner gates and historical verdicts remain unchanged.
