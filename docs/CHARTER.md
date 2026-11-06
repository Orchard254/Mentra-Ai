# Mentra AI — Research Charter

**Status:** Active research; official V0.3 unchanged. **Owner adjudication:** V0.41 final verdict is **TRANSFER CRITERION NOT MET**.

## Mission
Build a small original language model whose **understanding grows** through carefully chosen teaching and demonstrable reusable learning. A stronger teacher may design lessons, diagnose weaknesses and propose remediation, but the student must run independently after training.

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

## 2026-11-06 — New foundation directive (forward-looking only)
The owner replaces V0.47 as the next job with foundation V1: retain all previously mastered skills while reducing marginal examples/steps/parameter exposure and time, across >=5 fixed skills in >=2 families. See docs/foundation_v1/CHARTER.md. Above V0.42 boundary is historic, not the current authorization. No baseline authorized before harness self-test and approval.
