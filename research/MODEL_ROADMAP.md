# Mentra long-term model roadmap (owner, 2026-11-30)

Each version marks a **demonstrated capability milestone**, not more parameters, another network, or
merged code. Progress comes from better learning mechanisms, representations, memory and reasoning.
The versions are a direction, not a schedule. V1 is the current priority.

| Version | Central milestone |
|---|---|
| V1 | Learning, memory and basic reasoning |
| V2 | Generalization and knowledge construction |
| V3 | Autonomous discovery and self-directed learning |
| V4 | New representations, abstractions and cognitive development |
| V5 | Deep causal understanding and predictive intelligence |
| V6 | Multi-domain intelligence and knowledge synthesis |
| V7 | Advanced planning, strategy and long-horizon problem-solving |
| V8 | Collaborative intelligence and coordinated specialized cognitive systems |
| V9 | Scientific intelligence — independently developing, testing and refining theories |
| V10 | Highly general, adaptive intelligence that learns across unfamiliar domains |

## Meaning of the later generations

- **V5 — predictive intelligence:** understand mechanisms, investigate causes and anticipate
  consequences.
- **V6 — unified intelligence:** transfer principles across disciplines and combine knowledge into
  new solutions.
- **V7 — strategic intelligence:** plan complex objectives, manage dependencies and adapt when
  circumstances change.
- **V8 — collaborative intelligence:** coordinate specialized learning and reasoning systems while
  maintaining shared knowledge.
- **V9 — scientific intelligence:** generate hypotheses, design experiments, evaluate evidence and
  develop new theories.
- **V10 — general adaptive intelligence:** learn unfamiliar domains, develop new capabilities and
  solve diverse problems with minimal task-specific instruction.

## Architectural decision

Do not build ten separate neural networks, and do not assume each version needs a new architecture.
Versions arise from improvements to learning mechanisms, representations, memory, reasoning and
knowledge acquisition. A model reaches a version only when the capability is demonstrated on
held-out evidence.

## Current position

Below V1. Ordinary training produced closed-set two-hop and three-hop reasoning, broken-chain
detection and generalization to unseen entity names. The V1 gaps — binding facts to the right
subject and learning an unseen label from context — have been investigated through several bounded
lines and all are recorded as failures or withdrawn results. Accepted student `c91a3c2d…` is
frozen; no candidate was promoted.

## Working rule

Every proposed experiment names the rung it targets. Passing suites, merged code and read-only
instrument findings are not version evidence. A capability is reached only after held-out mastery,
retention and lineage gates pass on a real candidate.
