# Mentra — Concept Formation V1 (research scaffold)

**2026-11-09 | CPU-only | Separate from Foundation V1 and earlier Stage A**

## Direction from the owner

Learning should *change Mentra's reusable understanding* of what it observes, rather than collecting a larger library of complete examples. Mentra should be able to propose definitions in its own terms, apply concepts to novel cases, ask clarifying questions, incorporate counterexamples and correct itself.

This is a deliberately narrow first operational step. **It does not prove understanding of real-world meaning**. In V1, the teacher supplies the names of six externally grounded Boolean observations and the true/false functional outcome of an object. The learner does not perceive images, discover those features, learn new words, invent concept categories without labels, handle open-ended reasoning, or train any neural model. These remain open research requirements.

## Research hypothesis

A model that preserves only abstract, evidence-weighted hypotheses instead of raw example rows can form short, revisable definitions and predict outcomes on feature combinations not seen in training. This is a *necessary demonstration of abstraction*, not a sufficient demonstration of intelligence.

**Frozen architecture:** 
- Per concept, 6 observable Boolean features, candidate hypotheses consisting of conjunctions of 0 to 3 signed features. For six features the *fixed* hypothesis count is **233**. These candidates are a predefined representation bias, NOT autonomously discovered novel concepts.
- Scores are updated online by Bayesian feedback likelihood with 4% modeled observation noise and a simple complexity penalty. The learner maintains 233 floating-point hypothesis scores and an observation count, not the raw examples, names of previously seen objects, or example identifiers.
- The learner can generate a provisional rule (`define`), make a held-out prediction (`predict`), suggest an input change that would reverse its hypothesis (`minimum_counterfactual`), and identify an informative new observation (`ask_next`). An explicitly trusted teacher can correct an earlier label without replaying the whole training history (`correct`).
- JSON belief persistence contains only model parameters, feature schema and aggregate counts. No raw observation is included. State size is independent of the number of observations; it is *not* independent of future feature vocabulary or hypothesis complexity.

## Synthetic world and leakage controls

Observable features: `has_cavity`, `watertight`, `has_opening`, `absorbent`, `flexible`, `damaged`.

Separate teacher-only definitions (NOT imported by the learner):
- can_hold_liquid: cavity AND watertight AND NOT damaged
- can_absorb_liquid: absorbent AND NOT watertight
- can_pour_liquid: cavity AND watertight AND opening
- can_fold: flexible AND NOT damaged

Each task enumerates the 64 possible Boolean feature configurations, then uses a deterministic label-stratified partition of **40 training observations and 24 held-out unique feature configurations**. The partition ensures at least four held-out positives; it is constructed by the teacher/evaluator. The learner sees each training configuration only once as observations and receives no held-out labels. All tests are public research cases; **no hidden private terminal set exists**.

## Measured results — local standard-library experiment

Twelve isolated local unit tests pass using Python 3.13.5, without a neural model, GPU or optimizer. This local workspace has a lightweight placeholder `mentra/__init__.py`; the actual repository package imports PyTorch in `mentra/__init__.py`, so full-repository import/runtime verification remains outstanding. The learned hypothesis achieves **96/96 correct held-out predictions across four concepts** (24 per concept) with full positive recall and negative specificity. After 40 observations, its top-hypothesis definitions match the generating teacher rules.

| Concept | Learned belief on 24 held-out inputs | 1-nearest-example baseline | Majority-class baseline |
| --- | ---: | ---: | ---: |
| can_hold_liquid | 24/24 | 23/24 | 20/24 |
| can_absorb_liquid | 24/24 | 20/24 | 16/24 |
| can_pour_liquid | 24/24 | 22/24 | 20/24 |
| can_fold | 24/24 | 21/24 | 16/24 |
| **Total** | **96/96** | **86/96** | **72/96** |

**Critical negative diagnostic:** for an XOR concept (outside the conjunction hypothesis class), the model predicts only **17/24** held-out outcomes correctly, *yet has about 99.83% posterior mass in its wrong top hypothesis*. This is an important failure: posterior confidence over an incomplete hypothesis library is **not** calibrated evidence that a self-generated definition expresses real meaning. V1 lacks a robust model-misspecification detection mechanism. Preserve this negative result, do not replace it with a favorable rule from the same class.

## What this means and does NOT mean

- **Supported:** a fixed-size learned belief state can compress evidence, infer short feature-level regularities, form structured conditional definitions, revise a mislabeled observation, suggest an informative question and generalize to novel input combinations within its predefined hypothesis class.
- **NOT supported:** Mentra independently discovers new features or categories, achieves open-ended meaning comprehension, understands causality, learns language, handles disjunction/XOR, has well-calibrated unknown detection, integrates concepts into a reusable shared world model, or achieves no-forgetting continual learning.
- **Not a Foundation V1 result:** no changes to `benchmarks/foundation_v1_thresholds.json`, no change to prior a1/a2 or checkpoints, and no new Stage A arithmetic optimizer training. The code is purely additive on a new research branch.

## Next go/no-go gates

1. **Model misspecification and uncertainty:** avoid false confidence when no hypothesis adequately explains evidence. Predeclare OOD/XOR, contradictory-sensor and noisy-teacher tests, and gate definition production on predictive fit, not only posterior mass.
2. **Shared learned representations:** implement and independently compare a small neural or learned feature-inference model against this strong symbolic baseline. It must infer representations from observations rather than accessing the teacher's rule formulas.
3. **Novel feature combination and concept transfer:** train a shared representation on some affordances, introduce a held-out fifth affordance, and measure sample efficiency and retention without rehearsal. Track cumulative cost, not only held-out accuracy.
4. **Grounding and language:** ultimately expose Mentra to real descriptions/images/actions, distinguish observational correlation from intervention, and require explanations validated by counterfactual predictions. A readable definition alone does not establish understanding.

**Decision: GO for this bounded research scaffold; NO-GO for any claim of general semantic understanding or Foundation breakthrough.**
