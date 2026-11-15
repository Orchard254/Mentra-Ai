# Product vision — owner confirmed (2026-11-12)

**Current owner decision — 2026-11-15:** V2 is the only active development track. V1 and its F-series qualification/G00–G08 delivery program are archived reference, not prerequisites or routine-work gates. Keep their code, tests, accepted checkpoints and evidence unchanged; do not extend them. The current [agent policy](../../AGENTS.md) permits direct commits to working branches and verified fast-forward integration; PRs are only for owner-requested review, with no independent reviewer required for routine work. Conflicting instructions below are historical. V2 checkpoint integrity, held-out separation and measured learning/retention requirements remain in force.


**Canonical owner-approved teaching contract:** [MENTRA ACADEMY](LEARNING_CONTRACT.md). When older general-research wording differs, follow that contract: sequential lesson-by-lesson education and continual updates of **one student** are mandatory engineering behavior. External comparisons test efficiency claims; they do not determine whether Mentra uses a curriculum.

**Mentra is the owner's own general-purpose AI model with advanced reasoning and learning capabilities.**

- The actual student architecture, training pipeline and neural weights are developed under project control, **from initialization**, not renamed from an existing pretrained LLM.
- External open or licensed LLMs may be used as **teachers and data planners**; candidate explanations, examples and answers must be independently checked. Student inference must remain independent.
- The long-term differentiation is **understanding relations between words, objects, explanations, causes and concepts**, together with more capable generalization and fewer expensive training examples—not just bigger memorization.
- Teach concepts deliberately using prerequisite-based **K0 alphabet → K1 blending → K2 meaning/relations → sentence/paragraph → advanced subject** lessons. Assess every stage with unfamiliar questions, verify new transfer and earlier-skill retention, and promote the SAME evolving checkpoint only when criteria pass. Diagnose mistakes and generate targeted remedial lessons. This is the product's default learning process.
- The eventual product should support dialogue, reading/writing, reasoning, math, code, analysis and instruction following.

## Core product requirement: lifelong curriculum learning

**The product is a continual learner, not a model that is retrained from scratch for every grade or subject.** The owner explicitly intends an education-like progression inspired by Kenyan kindergarten-to-primary teaching: recognize symbols, combine letters/syllables, connect names with objects/actions, learn relationships, use earlier knowledge for increasingly complex tasks, and advance through subject competencies.

- **Persistent neural lineage:** start with one fresh Mentra student, then update **the same learned model state** for each new lesson or subject. Track parent and child checkpoint hashes, training-data lineage and stage mastery. Initial from-scratch pretraining for a new model lineage is allowed; changing grades must not silently reinitialize the learner.
- **Prerequisite teaching:** the curriculum specifies dependencies, current mastery, diagnostic evidence, remedial lessons, and readiness to advance. Completion of a lesson or text corpus alone is never graduation.
- **Continual retention at every step:** before and after each increment, evaluate newly taught and previously mastered abilities; failed retention is a blocked promotion, not a passed grade. Absolute zero forgetting cannot be promised; define tolerances and failure policy prospectively.
- **Recombinable knowledge:** assess unfamiliar word compositions, paraphrases, changed names, new relationships and transfer to later skills—not memorized training questions. Retention and transfer must use protected test sets, never exposed to teacher selection.
- **Measured improvement:** store a verifiable update of the native student weights and record examples, compute, additional memory, performance and negative outcomes. Teacher LLMs may help devise lessons, but student inference remains independent.
- **No artificial senses:** written symbol tasks are not actual hearing or seeing; audio/visual curriculum requires implemented, independently tested modalities later.

**Known current gap (2026-11-12):** `mentra.training.trainer` verifies same-data hashes on `--resume-from`, so training resumes a **single unchanged corpus**. It **does not yet provide verified sequential new-lesson learning**. No document or agent may describe checkpoint resume as proof of continual learning. Implement a separate auditable lesson-transition path with actual weights, regression tests and retention gates inside the existing `training`, `curriculum`, `memory` and `evaluation` responsibilities.

**Engineering versus science:** curriculum-driven continued updating and measuring earlier-skill retention are **mandatory product behavior** from the first sequential learner milestone. Proving *superior efficiency versus strong controls*, five-skill no-old-label-rehearsal learning, and broader scientific generalization remain **independently evaluated claims**; failure to prove superiority does not make the curriculum optional.

## Historical progress must not be erased

Mentra previously observed **scoped knowledge/skill transfer and accelerated target acquisition** in some experiments, alongside failures to retain all previously mastered skills. V0.46-a2 showed faster target acquisition in 6/6 completed mixed-pretraining comparisons, though 4/10 mixed runs were incomplete and prior pretraining exposure ruled out a proved **total-cost** reduction; V0.45 showed slower pretraining conditions in 10/10 paired seeds. Later verifier-query savings were real but not the same as neural training speed. [Research index](../../research/INDEX.md) preserves exact reports. Those results shape which mechanisms we reuse and how we measure progress.

## Two parallel scorecards

1. **Product:** independently runnable checkpoint, language capability, reasoning, coding, reliability, safety, throughput, latency and inference cost.
2. **Research:** sample efficiency versus strong scratch/fixed-curriculum controls; unseen-concept generalization; retention without rehearsing old labeled data; total teacher + student compute; bounded additional weights.

The five-successive-skills/two-rule-families criterion is a **research milestone**, not the definition of general intelligence or a product release. Negative experiments remain recorded.

## Non-goals for the initial foundation

Competing with frontier-scale LLMs immediately, claiming a scientific breakthrough from tiny arithmetic tests, training on arbitrary unlicensed Internet text, building a hosted chatbot without its own weights, or prematurely choosing paid GPU infrastructure.
