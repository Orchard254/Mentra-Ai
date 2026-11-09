# Mentra research direction: protected knowledge **and** verified reuse
Date: 2026-11-09. Status: **EXPLORATORY DESIGN ONLY / NOT OWNER-APPROVED FOR TRAINING**.

## Research question

Can Mentra acquire a skill from new examples while (1) preserving earlier behavior with **zero old-skill optimizer exposure**, (2) demonstrably reusing existing learned representations rather than merely attaching independent task specialists, and (3) reducing both marginal and cumulative examples/optimizer steps under a fair, bounded capacity budget?

**A protected skill is not necessarily shared knowledge.** The present Foundation V1 synthetic suite has a different unique two-byte cue for each task. A router or independent expert can exploit this. Per-task modules guarantee behavior preservation only with an immutable base, immutable old modules, and unchanged task selection; they do not prove forward transfer, autonomous rule discovery, or natural-language understanding.

This research note does **not** replace Foundation V1, change its frozen contract, amend a1/a2, promote a model, or authorize optimizer steps. Existing historical adjudications remain intact: V0.41 forward transfer not met; V0.42 provisional; V0.45 negative B/C transfer under its protocol; V0.46 inconclusive pretraining. The Foundation V1 understanding preflight and verified runtime gate are unfinished. The current stop boundary continues to apply.

## Mechanism decision: start from a minimal protected-feature comparator

**Candidate: frozen shared Transformer after the first learned skill, with small trainable modules on later skills.** Given original MentraLM dimensions (vocabulary 256, context 64, d=96, two blocks), use one frozen token/position embedding, shared attention/MLP stack, and tied output head. For each subsequent skill, install a low-rank residual update on selected linear projections, train only its new adapter, and freeze it after acquisition. Old adapters are never touched when a new skill arrives.

The task-aware function is `y_k = F(x; theta_base, phi_k)`, where `theta_base` and prior `phi_1..phi_(k-1)` are immutable. The input cue can select `phi_k` in the early experiment, but this must be labelled **TASK_AWARE / CUE_SUPPORTED**, not uncued inference.

**Preservation invariant:** if the base and all prior modules/buffers are unchanged, task selection for earlier inputs stays fixed, and inference is deterministic, their outputs remain identical before and after installing a new module. This is protection by construction, not experimental proof of shared intelligence. A learned skill-routing system would add an additional mutable failure point and must be evaluated independently.

**Critical concern:** after learning only S01 repeat-2, the base may contain little useful structure for S02 modular arithmetic. The new module might have to learn S02 independently, or might fail because embeddings/head are frozen. This is an intended falsification opportunity, not an excuse to increase capacity after seeing held-out results.

## Capacity accounting before experiments

`mentra/architecture_feasibility.py` is a pure-standard-library, zero-optimizer preflight that reads the exact frozen Foundation V1 git blob (`9e29c876ec584a629da3aa2fc056b532be0d47bf`), verifies MentraLM's **254,592** unique tied-head parameters, verifies 10 distinct cues, and estimates LoRA-style A/B weight counts. It does not construct, train, evaluate, or save a model.

For rank 4, two layers:

| Candidate placement | New scalar parameters per later skill | Extra slots for S02–S05 | Total base + modules after five skills |
| --- | ---: | ---: | ---: |
| Q and V projections only | 3,072 | 12,288 | 266,880 |
| QKV, attention output, MLP up/down | 12,288 | 49,152 | 303,744 |

These numbers exclude router implementation, buffers, optimizer state, wall/CPU time, and model checkpoint overhead. They describe **parameter slots, not learning efficiency or accuracy**. Full rank-4 placement adds 19.3% base parameters after four new modules; Q/V placement adds 4.8%. Both must report actual runtime/adapter and routing/storage costs in any future experiment. Capacity should be precommitted before seeing performance.

## Fair and falsifiable comparator ladder

**No rows below represent completed training.** Comparison is a proposed separate, owner-authorized future research protocol, not a replacement for Foundation V1's locked primary criteria.

1. **Scratch/full model** — independently initialized same 254,592-parameter model per new skill. Baseline for learning cost; no claimed retention.
2. **Independent specialist per skill** — allocate a complete fresh model with cue-based selection. Strong task-aware retention control, but no sharing and substantial cumulative storage.
3. **Protected learned base + small module** — learn S01 then freeze it; train a fixed-capacity new adapter on S02, S03, etc. The candidate of interest.
4. **Random frozen base + same module** — same frozen architecture and module capacity, but no useful learned S01 representation. Controls for a new module's independent ability to solve a skill.
5. **Unrelated learned base + same module** — matched prior training exposure on an unrelated skill, same capacity/data budget and fresh independent seeds. Controls for generic optimization/pretraining benefits unrelated to transferable structure.

Include paired fresh seeds, identical downstream examples, identical optimizer allowance, uniform evaluation schedule, independent initialization and predeclared adapter placements. Compare **within-family** pairs (e.g. periodic-2 to periodic-3; modular-sum to modular-difference) and **cross-family** negative controls (periodic-2 to modular-sum). Such exploratory pairs **must not** replace or cherry-pick the frozen S01→S05 primary Foundation chain. Never inspect Foundation confirmation or sealed examples while selecting designs.

To claim **representation reuse**, the protected *learned* base should outperform both random and irrelevant learned-base controls on new-skill generalization **at identical adapter capacity and on comparable sample/step budgets**. A faster adapter alone is not enough; account for source pretraining, old retention, added parameter storage and source-task correctness. Optional representation interventions should be preregistered (freeze, replace, or ablate learned features without retraining), and their causal interpretations should be limited to the interventions tested. Hidden-state similarity alone is not a reusable-knowledge proof.

To claim **system efficiency**, compare marginal AND cumulative examples and optimizer steps including the first skill/pretraining, score all old skills after each stage and report right-censoring. A zero-forgetting specialist without sample savings is a storage-for-stability tradeoff. Old-skill test examples may be used for read-only evaluation but **must never** enter a new-skill optimizer batch in breakthrough-candidate arms.

## Failure interpretation

- **Retention passes, reused base = random base:** modular storage works, but no evidence of useful shared representations.
- **Reused base beats random but not unrelated pretrained:** potential generic pretraining benefit; no source-specific reuse evidence.
- **Faster acquisition but more cumulative cost:** local positive transfer, not an economically efficient lifelong learner.
- **High task-cued accuracy, poor cue-neutral evaluation:** task-aware routing, not task inference; check whether inputs are genuinely distinguishable without cue. Never demand uncued prediction of contradictory targets for identical inputs.
- **S01 protected but S02 cannot learn with frozen head/embedding:** insufficient plasticity or missing primitives; do not change capacity after observing a confirmatory failure.
- **Shortcut baseline passes unseen-symbol/length/composition tests:** understanding is **not certified**, regardless of retention.
- **Synthetic passing results:** `RULE_LEVEL_ONLY` pending independently approved genuine-text bridge.

## Go/no-go sequence (research proposal, no training authorization)

**Gate A — static, allowed now:** verify exact source/contract identity, parameter-count algebra, unique cues, immutable files, deterministic capacity limits and all simple no-optimizer unit tests. Run in an actual checked-out branch, recording exact commands/output. A static PASS is *not* a model benchmark.

**Gate B — complete Foundation V1 understanding feasibility, still zero optimizer:** fully specify unseen-symbol-within-skill (symbols available outside target skill), beyond-train lengths, shifts, unseen compositions, target/mask definitions, split-hash and lookup/fixed-lookback shortcut controls. Fix runtime test execution; distinguish a genuine checked-out run from mirrored checks. Stop if impossible to construct within 12-symbol/64-position restrictions.

**Gate C — separate explicit owner approval required:** preregister task-aware architecture and capacity, actual optimizer/train paths, paired development streams/seeds, fairness controls, source-base acquisition cost, old-data exclusion, and fail-closed evaluation. Do **not** modify original Foundation threshold blob/a1/a2 or unlock `verify_authorization` by a workaround.

**Gate D — only after authorized positive evidence:** compare variants on new independent seeds, run the unchanged five-skill Foundation primary criteria if appropriate, then separately design the real-text bridge. Do not report a breakthrough from exploratory or task-cued retention alone.

## Literature grounding (mechanisms, not Mentra observations)

- Rusu et al., *Progressive Neural Networks* (2016), frozen task columns plus lateral connections. https://arxiv.org/abs/1606.04671
- Mallya and Lazebnik, *PackNet* (CVPR 2018), protected parameters via iterative pruning. https://openaccess.thecvf.com/content_cvpr_2018/html/Mallya_PackNet_Adding_Multiple_CVPR_2018_paper.html
- Kirkpatrick et al., *Elastic Weight Consolidation* (PNAS 2017), protecting important shared weights with a penalty; imperfect stability remains possible. https://doi.org/10.1073/pnas.1611835114
- Farajtabar et al., *Orthogonal Gradient Descent* (AISTATS 2020), protecting previous outputs by gradient projection; memory and scope need separate accounting. https://proceedings.mlr.press/v108/farajtabar20a.html
- *From task-aware to task-agnostic parameter isolation for incremental learning* (2025), task identity/routing distinction. https://link.springer.com/article/10.1007/s11063-025-11792-4

**Current empirical outcome: NONE.** This is an architectural hypothesis, budget calculation, and pre-experiment design; zero optimizer steps are part of its scope.


## Follow-up: current Foundation understanding probes are not merely missing code

The pure-data feasibility audit `python -m mentra.understanding_probe_feasibility` calls Foundation's actual deterministic split and payload generator. It checks the exact frozen protocol SHA and makes no model/optimizer calls. Current static results independently recomputed from the split algorithm:

| Skill | Unordered training starts | Existing validation starts | Unique training-start symbols | New validation symbols |
| --- | ---: | ---: | ---: | --- |
| S01 | 49 | 8 | 12/12 | 0 |
| S02 | 49 | 8 | 12/12 | 0 |
| S03 | 165 | 16 | 12/12 | 0 |
| S04 | 49 | 8 | 12/12 | 0 |
| S05 | 371 | 16 | 12/12 | 0 |
| S06 | 49 | 8 | 12/12 | 0 |
| S07 | 594 | 16 | 12/12 | 0 |
| S08 | 49 | 8 | 12/12 | 0 |
| S09 | 693 | 16 | 12/12 | 0 |
| S10 | 49 | 8 | 12/12 | 0 |

Therefore the current validation cannot prove unseen-symbol generalization within *any* skill; it tests held-out initial tuples, not alphabet novelty. For recurrence S02, even `ef` (no `j`) generates `efj...` by `(4+5)%12=9`, so excluding novel tokens from *starting tuples only* would leak them through outputs. A new prospective generator/split must audit the **entire scored training stream**, not just its initial conditions. Do not inspect sealed test keys when designing the revision.

Other distinct features: training payload length is at most 24, and T2 is 48–63, so T2 does offer length extrapolation. However the length-63 T2 input already consumes 64 positions including header, making an additional absolute positional shift impossible for that length. The current one-skill-per-sequence generator cannot evaluate novel two-rule compositions without a separately specified composition task.

**Warning about anti-shortcut certification:** For an exact periodic-p task, an adaptive p-step lookback is *the true rule*, not necessarily an invalid shortcut. A gate that automatically rejects any fixed-lookback result performing well on each probe can reject an exact legitimate periodic-rule solver. Predeclare what distinguishes an uninformative memorizer from the target algorithm, and test novel combinations/interventions that separate them, rather than declaring every successful compact algorithm a disqualifying shortcut. This is a protocol-design risk, **not** a new historical experimental verdict.

These findings mean future feasibility work must be designed before owner authorization of optimizer work. They do not justify relaxing the locked a1/a2 breakthrough requirements or using confirmation/sealed rows for design.

Additional reading:
- van de Ven, Tuytelaars and Tolias, *Three types of incremental learning*, Nature Machine Intelligence (2022), task-aware vs task-agnostic distinction. https://pmc.ncbi.nlm.nih.gov/articles/PMC9771807/
- Geirhos et al., *Shortcut learning in deep neural networks*, Nature Machine Intelligence (2020), test robust generalization beyond easy shortcuts. https://doi.org/10.1038/s42256-020-00257-z
- Wang et al., *Self-Expansion of Pre-trained Models with Mixture of Adapters for Continual Learning*, CVPR (2025), reuse-vs-expand architecture with explicit model growth accounting. https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Self-Expansion_of_Pre-trained_Models_with_Mixture_of_Adapters_for_Continual_CVPR_2025_paper.html

**Execution boundary:** New tests are checked into the draft research branch, but have not been run from a checked-out repository. Static split counts were independently recomputed; they are not a substitute for exact-source test execution.


## Stronger result: all five recurrence selection sets have full two-back lookup coverage

`python -m mentra.transition_coverage_feasibility` is another pure-standard-library, **zero-model, zero-optimizer** diagnostic. It uses the existing task-specific train-start support and original allowable 7..24 training lengths, enumerates each *scored* two-back context and its next-symbol target, builds a finite context→target dictionary for each recurrence skill, then evaluates **selection-only** T1 and T2 last-token cases (not sealed). A separate independent reimplementation enumerated the same deterministic rules and produced:

| Recurrence skill | Training-support distinct two-back states / 144 | Selection T1 lookup correct | Selection T2 lookup correct |
| --- | ---: | ---: | ---: |
| S02 sum | 143 | 288/288 | 256/256 |
| S04 difference | 143 | 288/288 | 256/256 |
| S06 weighted a+2b | 142 | 288/288 | 256/256 |
| S08 weighted 2a+b | 36 | 288/288 | 256/256 |
| S10 affine | 144 | 288/288 | 256/256 |

**Interpretation:** every two-token state used by the current recurrence selection prompts is in the **reachable scored training-example support** for that skill. A deterministic task-aware finite lookup can achieve 100% without inferring the modular arithmetic law at test time. This is **not** a trained model's measured performance. Actual stochastic training batches may see fewer states; the calculation establishes possible exposure, not actual exposure.

Do not conclude the periodic-task family has the same defect: its train/holdout splits exclude *entire unordered p-symbol sets*, so a literal stored p-token-context dictionary cannot simply retrieve heldout sets; copying from p positions earlier is a different, generalizing algorithm. Each family needs its own genuine shortcut comparator.

**Decision implication:** existing recurrence T1/T2 scores, even if a future neural model attains them, cannot be called unseen-transition mathematical generalization without additional disjoint-transition or causally informative probes. The proposed frozen-base transfer experiment must include an anti-lookup recurrence condition **before** training, with documented feasibility and sampling coverage, and must label old evaluation as `KNOWN_TRANSITIONS_TASK_AWARE`. The locked Foundation protocol and earlier results are not rewritten. New prospective tests require approval and separate preregistration.
