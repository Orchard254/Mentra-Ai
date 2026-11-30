# Mentra development roadmap (owner, 2026-11-30)

Central vision: build Mentra's own neural language model from scratch, progressing from a
foundational learner into an increasingly capable, adaptive intelligence.

Each version marks a **measurable increase in what Mentra can learn, understand, reason about or
accomplish**. Versions are capability milestones, not bigger models, separate networks or merged
code. The ten-version vision is not abandoned when another interesting idea appears. Natural-language
learning belongs to the progression from V1 onward; it is not a separate project or a later phase.

## Roadmap at a glance

| Version | Central milestone |
|---|---|
| **V1 — first major milestone** | Learning, memory and basic reasoning, with foundational language ability |
| V2 | Generalization and knowledge construction |
| V3 | Autonomous discovery and self-directed learning |
| V4 | New representations, abstractions and cognitive development |
| V5 | Deep causal understanding and predictive intelligence |
| V6 | Multi-domain intelligence and knowledge synthesis |
| V7 | Advanced planning, strategy and long-horizon problem-solving |
| V8 | Collaborative intelligence and coordinated specialized cognitive systems |
| V9 | Scientific intelligence — independently developing, testing and refining theories |
| V10 | Highly general, adaptive intelligence that learns across unfamiliar domains |

## V1 — Foundational language and learning

Goal: the first usable Mentra — an independently operating neural language model with basic
comprehension, generation, memory and reasoning.

**Language development**
- Learn vocabulary and word usage from text; learn sentence structure and grammatical patterns.
- Learn through next-token prediction and develop contextual word and sentence representations.
- Generate coherent text; understand basic questions and instructions; maintain basic conversational
  context.

**Learning and intelligence**
- Learn facts, concepts and relationships; retain learned knowledge; connect multiple facts.
- Perform basic multi-step reasoning; recognize when information is insufficient.

**Expected outcome:** conversation in natural language. You teach it information and ask questions
about what it learned. Abilities remain limited, but answers come from its own model.

## V2 — Generalization and knowledge construction

Goal: move beyond memorizing training examples. Understand paraphrases and different sentence
constructions, unfamiliar vocabulary in context, and references across sentences. Transfer concepts
to unfamiliar situations, combine existing knowledge to derive new information, distinguish known
facts from inferred conclusions, and learn new knowledge without damaging old knowledge.

## V3 — Autonomous discovery and self-directed learning

Goal: Mentra directs its own learning. Use conversation to find missing information, ask meaningful
follow-up questions, learn through explanations and dialogue, maintain objectives and context.
Identify knowledge gaps, decide what evidence would help, form learning objectives, learn from
experience and assess whether new knowledge is reliable.

## V4 — New representations and cognitive development

Goal: improve how Mentra represents and organizes knowledge internally. Understand abstract
language, concepts beyond individual words and deeper semantic structure. Discover general principles
from examples, develop new internal representations when existing ones are insufficient, and split,
combine and reorganize representations for more sophisticated reasoning.

## V5 — Causal and predictive intelligence

Goal: move from recognizing relationships to understanding mechanisms and consequences. Handle
causal explanations, hypothetical and counterfactual statements, temporal sequences and conditional
situations. Distinguish correlation from causation, build causal models, predict outcomes, compare
predictions with observation and revise models when evidence disagrees.

## V6 — Multi-domain intelligence and knowledge synthesis

Goal: make knowledge transferable across fields. Understand specialized terminology, recognize
shared concepts expressed differently, combine multiple sources. Transfer principles between
disciplines, connect isolated knowledge, synthesize new explanations and solutions, and recognize
when a principle does not transfer safely.

## V7 — Strategic intelligence

Goal: handle complex objectives requiring sustained reasoning and adaptation. Understand complex
instructions and multiple constraints, communicate plans and trade-offs, track objectives over long
interactions. Break large problems into tasks, plan action sequences, evaluate strategies, monitor
progress and revise plans when circumstances change.

## V8 — Collaborative intelligence

Goal: coordinate specialized capabilities without losing unified intelligence. Exchange knowledge
between specialized components, integrate perspectives, maintain shared context. Coordinate
specialized learning and reasoning systems, share representations and knowledge, resolve conflicting
conclusions and combine capabilities on complex tasks.

## V9 — Scientific intelligence

Goal: investigate questions and produce evidence-supported discoveries. Interpret scientific
literature, formulate precise questions, communicate hypotheses and findings, evaluate explanations.
Generate hypotheses, design experiments, identify confounders, evaluate evidence, refine or reject
theories and preserve reproducible discoveries.

## V10 — Highly general, adaptive intelligence

Goal: learn unfamiliar domains with minimal task-specific instruction. Understand diverse language
forms, interpret unfamiliar instructions, learn new linguistic patterns from limited experience,
communicate complex conclusions. Acquire unfamiliar capabilities, develop new representations and
learning strategies, transfer knowledge across distant domains and direct its own intellectual
development.

## Two connected development dimensions

**Natural-language capabilities** — vocabulary and token representations; sentence structure and
language modeling; contextual and semantic comprehension; text generation and conversation;
complex language understanding.

**Learning and intelligence** — learning and memory; relationships and reasoning; generalization
and abstraction; discovery and prediction; autonomous learning and adaptation.

They share the same learning and representations. Language supplies what the learner must represent
and process; learning and reasoning mechanisms let the model use what language expresses. Neither
dimension substitutes for the other.

## Architectural decision

Do not build ten separate neural networks, and do not assume each version needs a new architecture.
Progress comes from better learning mechanisms, representations, memory and reasoning.

## Where Mentra stands

The accepted checkpoint demonstrates constrained relational and multi-hop reasoning. Reliable
transfer to unfamiliar labels and subject-specific knowledge binding remain research challenges. A
complete natural-language modeling and generation capability has **not** been demonstrated.
Weight-space programming is paused. The accepted checkpoint remains protected.

## Path toward the first release — four connected V1 objectives

1. **Strengthen the learning foundation** — representations, knowledge binding, reasoning and
   retention.
2. **Develop language modeling** — train on natural-language text with an appropriate
   language-modeling objective.
3. **Develop comprehension and generation** — establish question/instruction understanding and
   coherent responses from its own network.
4. **Integrate and evaluate** — connect capabilities to the existing chatbot interface and test the
   complete learning-and-conversation experience.

Research serves these objectives; it is not an endless sequence of experiments.

## Working rule

Every experiment names the rung and objective it targets. Passing suites, merged code and read-only
instrument findings are not version evidence. A version is reached only when its capability passes
held-out mastery, retention and lineage gates on a real candidate.
