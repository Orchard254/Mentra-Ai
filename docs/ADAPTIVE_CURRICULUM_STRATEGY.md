# Mentra — Owner's adaptive-learning approach

**Owner-confirmed concept, 2026-11-12.** This is a development direction, not proof that Mentra presently learns efficiently.

## The problem to address

Increasing data/model scale alone is costly and may eventually face constraints on suitable high-quality training material. The owner's hypothesis is that a **selective, diagnostic and concept-oriented training process** could help a *new, independently trained* neural model learn useful generalizable skills from fewer high-quality examples. The end product remains **Mentra, the owner's own general-purpose model with reasoning and advanced learning**, not an automated teacher, a benchmark harness or an API wrapper.

## Model provenance decision

- **Student is not initialized from a third-party pretrained LLM.** Train native Mentra weights from a documented initialization using project-controlled model code. Do not represent distillation from another model as training on human-independent knowledge or as a completely original architecture.
- **External pretrained/open-weight models may be used as optional teachers**, lesson planners, critics, and candidate-example generators; their weights are never silently treated as Mentra's own student weights. Assess licenses, permitted outputs, access cost and attribution.
- Use original, licensed, verified and suitably diverse supporting text as needed to teach prerequisite language competence. Training from scratch **does not eliminate** the need for broad language exposure or prevent memorization by itself. Avoid pointless bulk replication, random hashes and unverified low-value text where feasible.
- Model inference and stored skill acquisition must function **without calling the teacher**.

## Hypothesized training loop

1. **Choose a conceptual capability** with explicit prerequisites, e.g. understanding quantities, then single-digit addition, then carrying and larger numbers. Define what successful generalization means before training.
2. **Construct targeted learning material** with explanations, worked examples, controlled contrasts, counterexamples and meaningful problem-solving variation. Teachers may propose material; independent checkers or authoritative sources must validate answers and relevant premises. Prefer automatically verifiable ground truth (e.g., arithmetic via software) where possible.
3. **Train actual student neural parameters** on the accepted examples. Preserve the optimizer budget, number of tokens/examples, teacher compute, generation cost, model architecture and checkpoint provenance.
4. **Evaluate on untouched problems** with independently constructed splits—new numbers, longer compositions, altered wording, irrelevant details and combinations not present in the training data. Tests must challenge shortcuts; familiar-format accuracy alone is not understanding.
5. **Diagnose failure categories**, not just the score: counting versus arithmetic, multi-digit carry failures, language parsing errors, length generalization, inconsistent procedure, or earlier-skill regression.
6. **Choose the next lesson from weaknesses**, rather than increasing a single enormous training set; if mastered, move to a related skill, then an unrelated family. Protect old knowledge without old-example rehearsal where scientifically required.
7. **Measure total efficiency** against fair controls, including fixed curriculum, random lesson sampling, standard supervised from-scratch training, isolated skill models, and prior-skill reused versus not reused. If teacher inference generates many examples, charge those costs as well.

## Evaluation and scientific limits

- Self-generated teacher explanations or chain-of-thought narratives are **training hypotheses, not verified reasoning truth**. Prefer concise validated steps, executable checks and exact answers.
- Do not train on final tests, repeatedly tune on a sealed test set, leak old examples across tasks, or call a short grammar exercise general intelligence.
- Structured semantic relationships may be learned in distributed neural representations; a hand-coded knowledge graph or supplied arithmetic algorithm does not prove that the student discovered the relationship. Validate transfer and composition through behavior.
- Synthetic data alone can perpetuate teacher mistakes, narrow coverage and style artifacts; grounding and data diversity matter. Open-weight teacher models are optional sources, **not reliable oracles**.
- A curriculum can hurt due to order dependence and catastrophic forgetting. Keep negative experiments, capability-specific retention and matched-cost baselines.
- A small randomly initialized model cannot be expected to immediately learn deep language understanding from a few curated explanations: the base model must first demonstrate a sufficient language/representation foundation. Scale data and compute based on measurement, not slogans.

## First practical demonstration

Train and evaluate Mentra's **quantities → addition → multi-digit carry** curriculum, with matched raw-data budgets and objective arithmetic validation. Compare:
1. adaptive targeted lessons selected from diagnosed student errors;
2. fixed prewritten curriculum of equal quality and token budget;
3. random matched examples; and
4. separate scratch model / no-prior-feature reuse when measuring skill transfer.

Hold out new number combinations, wider digit lengths and different linguistic presentation. Record accuracy for each subskill and all old skills after new updates, total data tokens, optimizer steps, wall/CPU/GPU time, extra stored parameters and teacher-generation work.

This is an **early measurable demonstration**, not evidence of general-purpose competence by itself. In parallel build the general language model product track: robust reading/writing/instruction following, independent model weights and useful inference.

## Decision rule

Do not declare the data-bottleneck hypothesis solved merely because adaptive teaching beats a weak random baseline or because an old frozen module preserves prior answers. Require an equal-capability strong baseline, generalization outside lesson templates, measured all-in cost and repeatability on genuinely independent heldout seeds.
