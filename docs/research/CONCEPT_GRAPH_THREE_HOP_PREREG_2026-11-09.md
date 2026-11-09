# Mentra Concept Graph V1 — three-hop knowledge reuse (prospective protocol)

**2026-11-09. Protocol to be committed BEFORE evaluating any of the five fresh seeds.**

## Goal and what counts

Test if a compact, incremental learner can **acquire an abstract relationship from externally labeled evidence**, reuse *two* existing learned concepts to construct a new concept, reuse that new concept with a raw property to construct a second, and then reuse that second learned concept with a third prior to construct a third. The source concepts and earlier targets must not be retrained or updated; new target observations must not replay previous examples.

This is a *synthetic Boolean-mechanism* test. Feature semantics, boolean operator family, teacher labels and finite eight-bit feature world are supplied by the experimenter. A positive outcome does NOT demonstrate natural-language meaning, causal knowledge, unsupervised concept discovery, a shared neural learning loop, lower cumulative cost, or general intelligence.

## Data, structure and seeds (locked)

- Eight externally supplied Boolean features, 256 possible feature combinations. Each seed gets an independently SHA-256-ranked input split: **80 source-training, 40 target1, 40 target2, 40 target3, 56 held-out**. All five sets pairwise disjoint.
- Three prior source concepts, each learned separately from **80 supervised labels**, all source models frozen before any new-target observations: source A = parity of 3 properties, source B = parity of 3 other properties, source C = parity of a third 3-property group. Source feature positions are **seed-specifically permuted** using `MENTRA_CONCEPT_GRAPH_CHAIN_V1_20261109|features|seed`; learned model sees raw features and feedback, not hidden source formulas.
- Target 1 = sourceA XOR sourceB; Target 2 = learnedTarget1 AND one separately permuted observable property; Target 3 = learnedTarget2 XOR sourceC. The graph is **never told the relevant primitive pair**. It searches all two-node combinations among all eight raw properties and all available frozen concepts, synthesizes their 2-input Boolean rule from streaming counts, and emits a provisional definition only if supported candidates agree across unlabeled domain. New learned concepts are frozen for downstream use.
- Development seeds already inspected: **7821, 7822, 7823**. Replication seeds **7931–7935**, fixed NOW, never used in design, to be evaluated once, all five reported even if some fail. They are *public prospective seeds*, NOT cryptographically sealed confirmation.
- Evaluation checkpoints at **24, 32 and 40** new observations for every target. No early stopping or threshold retuning after results. Each arm receives the same 40 training examples.

## Required controls

1. Correct source knowledge: all three frozen priors, then all earlier frozen derived targets (without a task-specific source hint).
2. **Missing-prior ablation**: stage1 omits source B, later stages omit the immediately needed derived target; equal fresh target labels.
3. **Raw-feature scratch**: existing `StreamingConceptComposer(max_arity=4, min_context_support=2, min_observations=24)`, same target labels, no prior concepts. This baseline has different expressivity and storage budget; it is a mechanistic—not parameter-matched—comparison.
4. **Misleading prior**: train a plausible but wrong Target1 = sourceA OR sourceB on its original 40 feature vectors, freeze it, then supply it instead of the correct Target1 for Target2. Check whether it claims a supported wrong definition. These extra 40 *synthetic control labels* count separately from the main pipeline.
5. **Unsupported concept negative test**: 3-source simultaneous XOR cannot be represented by a two-node composer; return `NO_SUPPORTED_TWO_NODE_RELATION` rather than a spurious confident definition. This is a developmental guard, not a fresh sealed robustness test.

## Primary pass/fail contract

**Mechanistic three-hop feasibility pass** only if at least **4 of 5 seeds** meet ALL: all three targets each score **56/56 correct with 56/56 coverage** by checkpoint 40; source-selection explanation identifies the relevant source pair on each task; all frozen previous concepts remain unchanged; no prior examples reach a later target; the first two control arms **do not master all three tasks**; no extra source labels are omitted from cost accounting. Wrong-prior control must fail to certify Target2 on at least 4/5 seeds. If any condition fails, label NO-GO or INCONCLUSIVE with individual failures. At most 3 seeds passing is NO-GO.

Report per checkpoint: full correct, covered, selective accuracy (null if no coverage), actual labels including pretraining, elapsed wall times, count slots, source choices and explanations, model state fingerprints. Right-censored control mastery must not be equated with observed acquisition at checkpoint 40. The synthetic full feature universe may be enumerated **without teacher outcomes** for deciding agreement, but this cannot scale to open-world experience.

## Pre-commit exact source SHA-256

- `mentra/concept_graph.py`: `f2eeae004e1ae9985afca317d0913722dcfc9ac4fe906faa23eebb3f08f20b72`
- `mentra/concept_graph_chain_study.py`: `e69b8e7bb5fbffa81167e2d99ada5cf9de2122974fe9754b922426d7c34c942f`
- `mentra/concept_graph_study.py` (earlier two-hop developmental trial): `ad0090f33f5246d03a2cbf8e476b31c9a9fc53641890de908854ccd0a8cb4479`
- `tests/test_concept_graph.py`: `6f2494bd508083698555302d34b332c307db75169124870e9c82699dbccb9105`
- `scripts/run_concept_graph_cpu.sh`: `1ab624896214f321cfa3e8bdfebaa6cb2f5358d2e72dad9dc3a07381d9678b88`

Local verification before replication: 67/67 scoped tests passed, run in five independent unittest modules (12 base, 14 guard, 19 composition, 12 earlier reuse, 10 graph); an all-module combined run had timed out and is not represented as completed. Python 3.13.5 stdlib only. This isolated research workspace uses a lightweight `mentra/__init__.py`; full native GitHub checkout and CI are not verified. GitHub Actions must NOT run while credits are unavailable. Foundation V1 frozen thresholds and historical conclusions may not be edited.

## Post-evaluation disposition

Even a complete pass is ONLY **synthetic reusable-compositional-knowledge feasibility**, not the owner's broad meaning/learning breakthrough. A separate future gate requires completely new concept families, noisy/misleading evidence, unseen feature vocabularies, an independently controlled terminal test, cumulative cost advantage, and a shared learner capable of improving representations beyond a fixed Boolean grammar.
