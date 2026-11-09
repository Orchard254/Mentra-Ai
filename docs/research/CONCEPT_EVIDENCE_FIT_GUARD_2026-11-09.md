# Mentra Concept V1: Evidence-Fit Guard (exploratory follow-on)

**2026-11-09 | Separate additive Concept Formation PR #26 | CPU / Python standard library only**

## Motivation and observed failure

The V1 model maintains a posterior across 233 hard-coded signed-conjunction hypotheses and does not retain example histories. This gives it a useful compressive concept representation *within* its restricted hypothesis class, but posterior confidence is conditional on **one of those candidates being correct**. The existing XOR test scored only 17/24 on untouched inputs even while its best *wrong* hypothesis had 99.83% posterior mass. Belief concentration is **not** proof of a valid concept or meaning.

## Implemented design

`mentra/concept_guardrails.py` adds a `GuardedConceptBelief` wrapper around the existing V1 learner. No change to original V1 models, train/test splits, result files, or Foundation gates. For each new observed `(features, outcome)` it tracks:

- **Pre-update log predictive score** of the existing concept belief on the actual observed outcome (before seeing that outcome).
- **Pre-update label-only Beta(1/2,1/2)-Bernoulli predictive log score** as a simple fallback comparator; this baseline does not see features.
- Count of *confidently contradicted* predictions (probability >= 0.9 on the wrong binary outcome).
- Number of observations and positive outcomes. These are aggregate scalars, not stored examples or identities.

For a **developmental heuristic only**, after at least 20 observations the monitor raises `MODEL_FIT_MISMATCH_SUSPECTED` when at least four confident contradictions have accumulated **and** the concept model's total prequential log score is worse than the label-only model by at least ln(10). It then refuses to produce a definition or a binary prediction, returning an explicit unknown state, and recommends broadening the explanation model and verifying feedback. The `explain()` method distinguishes this model failure from ordinary low confidence and from a stale audit after teacher correction. This alert means **the current model, its assumed observation noise, or the teacher's feedback process is inadequate**; it does not identify which problem is responsible.

With fewer than 20 observations, definitions are withheld as `INSUFFICIENT_FIT_EVIDENCE` even if the top in-class hypothesis seems compelling. In normal in-class settings, the model can still produce provisional definitions, but `NO_MISMATCH_DETECTED_NOT_CERTIFIED` is **not** a certification of meaning.

Teacher-provided corrections adjust underlying posterior scores but **invalidate** the historical prequential fit audit: without replaying the ordered evidence, that historic predictive score cannot be corrected exactly. After a correction the monitor emits `EVIDENCE_REAUDIT_REQUIRED`, withholds definitions, and requests fresh verified evaluation. Persisted JSON state stores the bounded hypothesis scores and monitoring aggregates, not raw observations; malformed state is refused, but the JSON is **not cryptographically authenticated**.

## Developmental measurements (40 seen / 24 never-seen configurations per case)

| Public synthetic concept | Guard coverage | Correct among accepted | Fit status |
| --- | ---: | ---: | --- |
| `can_hold_liquid` | 24/24 | 24/24 | No mismatch detected |
| `can_absorb_liquid` | 24/24 | 24/24 | No mismatch detected |
| `can_pour_liquid` | 24/24 | 24/24 | No mismatch detected |
| `can_fold` | 24/24 | 24/24 | No mismatch detected |
| XOR of two features | **0/24** | **Undefined** (abstained) | Model/feedback misfit suspected |
| OR of two features | **0/24** | **Undefined** (abstained) | Model/feedback misfit suspected |
| `(feature0 AND feature1) OR feature2` | **24/24** | **18/24** | **Missed failure** |

**Do not treat abstention as improved accuracy.** The XOR and OR baseline ungated systems retained their original 17/24 prediction accuracy; guard coverage is zero and selective accuracy is undefined. The AND/OR condition is a concrete **false negative**: a complex rule outside the conjunction class may still produce enough apparent predictive fit to escape this heuristic. A mismatched observation-noise process can also trigger the same warning; two intentionally flipped teacher labels did not trigger it in a development check, but eight flipped labels did. The method is not guaranteed to distinguish sensory noise, data corruption, missing features, and unsupported composition.

These thresholds were chosen **after inspecting the existing public XOR/OR example outcomes**. Therefore these results are **in-sample heuristic development**, not independent validation, calibration, terminal confirmation, or evidence of unsupervised semantics.

## Verification and scope

Run offline using `bash scripts/run_concept_guard_cpu.sh`. It uses only the standard library, without GPU, PyTorch, backpropagation, model-weight updates, network or GitHub Actions. The source remains additive: original Concept V1 public data and negative controls stay unchanged. The file-backed local workspace does not provide an exact complete GitHub checkout; the original `mentra/__init__.py` import path and complete original Foundation suite have not been executed as part of this check.

The monitor adds a fixed number of scalar counters and log-score accumulators per concept (no raw examples) but still uses the **fixed 233-hypothesis library** and teacher-given observable features. This is a failure-detection scaffold, **not yet learning a new kind of meaning or inventing new features**.

## Next stage, before declaring progress in understanding

1. Freeze this exploratory heuristic and evaluate on **fresh, independently composed rules and noisy-feedback scenarios**, with false-positive rates, false-negative rates and coverage/correctness separately.
2. Develop an expandable **learned representation** that can express disjunctions and relational compositions rather than being trapped in the current fixed conjunction set; preregister comparison to both the bounded symbolic learner and simple example retrieval.
3. Add teacher interaction to request distinct evidence for sensor failure versus new concept structure, and compare what was learned before and after correction, without storing raw episodes in permanent concept memory.
4. Only later: language grounding and multi-concept continual retention, subject to independent experimental gates. No Foundation certification or language understanding claim from these toy-world results.
