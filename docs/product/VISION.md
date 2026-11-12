# Product vision — owner confirmed (2026-11-12)

**Mentra is the owner's own general-purpose AI model with advanced reasoning and learning capabilities.**

- The actual student architecture, training pipeline and neural weights are developed under project control, **from initialization**, not renamed from an existing pretrained LLM.
- External open or licensed LLMs may be used as **teachers and data planners**; candidate explanations, examples and answers must be independently checked. Student inference must remain independent.
- The long-term differentiation is **understanding relations between words, objects, explanations, causes and concepts**, together with more capable generalization and fewer expensive training examples—not just bigger memorization.
- Teach concepts deliberately, evaluate held-out behavior, categorize mistakes, generate targeted further lessons, verify genuine transfer and revisit only missing skills.
- The eventual product should support dialogue, reading/writing, reasoning, math, code, analysis and instruction following.

## Two parallel scorecards

1. **Product:** independently runnable checkpoint, language capability, reasoning, coding, reliability, safety, throughput, latency and inference cost.
2. **Research:** sample efficiency versus strong scratch/fixed-curriculum controls; unseen-concept generalization; retention without rehearsing old labeled data; total teacher + student compute; bounded additional weights.

The five-successive-skills/two-rule-families criterion is a **research milestone**, not the definition of general intelligence or a product release. Negative experiments remain recorded.

## Non-goals for the initial foundation

Competing with frontier-scale LLMs immediately, claiming a scientific breakthrough from tiny arithmetic tests, training on arbitrary unlicensed Internet text, building a hosted chatbot without its own weights, or prematurely choosing paid GPU infrastructure.
