# Mentra AI — Research Charter

**Status:** Active research; official V0.3 unchanged. **Owner adjudication:** V0.41 final verdict is **TRANSFER CRITERION NOT MET**.

## Long-term product mission
Build **Mentra as the owner's own general-purpose, independently runnable AI model with advanced learning and reasoning capabilities**, with model code, trained weights/checkpoints, training and inference workflows, and increasingly useful language and reasoning capabilities under the project's control. This is a model-building undertaking, **not** a chatbot/API wrapper, teacher interface, or research score alone. Existing neural network methods can be used without pretending they are novel; the trained student must function independently of any external teacher after training.

The desired product ultimately supports helpful conversation, writing, coding, analysis, question answering and problem solving, backed by independently validated trained weights. [Product vision](PRODUCT_VISION.md) defines milestones for this model capability track; small-grammar research benchmarks remain useful but are not themselves the product.

## Distinctive scientific hypothesis
As Mentra grows, its own learning should make subsequent learning more efficient: preserve old abilities without replaying old labeled examples, selectively reuse previous knowledge, generalize to unfamiliar mechanisms and reduce the complete cost of mastering comparable new tasks. Teacher-guided lessons are merely one possible technique for achieving this. The five-new-skill/two-family criterion is an **intermediate scientific milestone**, not the definition of the final model.

## Meaning of growth
- **Forward transfer:** learning a verified earlier pattern reduces the examples needed to master a genuinely different later pattern, compared with independently initialized scratch and appropriate control arms, under preregistered paired conditions.
- **Retention:** newly learned skills do not erase previously independently qualified capabilities; use independent, role-specific regression checks, not only aggregate accuracy.
- **Composition:** independently learned relationships can be applied together to new combinations and situations, including counterfactual tests, rather than relying on memorized local templates.
- Report all three separately. Passing one does **not** imply the others.

## Scientific scope and claim limits
Next-token prediction is the training signal, **not** automatic evidence of understanding. Symbols, order, binding and rules are hypotheses to test; they are not compulsory sequential lessons. Attention and position embeddings enable behaviors but do not guarantee their use. Synthetic sequence-rule successes are useful diagnostics; **they are not evidence of language understanding, semantic reasoning or causal inference**. Span copying, marker selection and position-based answers must never be called semantic role understanding.

## Operating commitments
Keep the official V0.3 checkpoint and qualified V0.36 research lineage distinct from scratch synthetic models. Keep the model CPU-trainable and unchanged unless evidence and the owner authorize modification. Pre-register before execution, test genuine generalization and retention, preserve failures and censored runs, and stop at the authorized boundary. No model promotion without an independently verified graduation gate.

## Current boundary
V0.39–V0.41 rule experiments are closed. V0.41's forward-transfer criterion was **not met**. V0.42 cycle-3 scratch-only protocol has been preregistered; no training is authorized.
