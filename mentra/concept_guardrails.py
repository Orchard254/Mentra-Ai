"""Evidence-fit guard for compact concept beliefs (CPU, standard library only).

The Bayesian posterior ranks hypotheses *inside its finite class*, not the
probability that the class itself describes reality. This wrapper tracks a
streaming, pre-update predictive log score against an unconditioned
Beta(1/2,1/2)-Bernoulli reference and counts confident contradictions.

A conservative *exploratory* heuristic can block unsupported definitions.
It is neither a calibrated OOD detector nor a learned representation.
The thresholds were chosen after inspecting public XOR/OR diagnostics; results
using them are developmental only and cannot certify general reliability.

No raw example records, feature vectors, object IDs, or labels are retained.
"""
from __future__ import annotations

from dataclasses import replace
from math import isfinite, log

from mentra.concept_beliefs import ConceptBelief, ConceptDefinition


class GuardedConceptBelief:
    FORMAT = "MENTRA_CONCEPT_EVIDENCE_MONITOR_V1"
    MIN_OBSERVATIONS = 20
    MIN_CONFIDENT_CONTRADICTIONS = 4
    REQUIRED_LOG_BF = -log(10.0)
    CONFIDENT = 0.9

    def __init__(self, concept_name: str, feature_names: tuple[str, ...], **kwargs):
        self._belief = ConceptBelief(concept_name, feature_names, **kwargs)
        self._positives = 0
        self._model_log_score = 0.0
        self._reference_log_score = 0.0
        self._confident_contradictions = 0
        self._audit_valid = True
        self._corrections = 0

    @property
    def observations(self) -> int:
        return self._belief.observations

    @property
    def hypothesis_count(self) -> int:
        return self._belief.hypothesis_count

    def observe(self, features: tuple[bool, ...], outcome: bool) -> None:
        # Validate first. A rejected sample cannot change diagnostics or beliefs.
        self._belief._check(features)
        if type(outcome) is not bool:
            raise TypeError("OUTCOME_MUST_BE_BOOLEAN")
        p = self._belief.predict_probability(features)
        q = (self._positives + 0.5) / (self.observations + 1.0)
        if not (0 < p < 1 and 0 < q < 1):
            raise AssertionError("INVALID_PREQUENTIAL_PROBABILITY")
        model_increment = log(p if outcome else 1-p)
        reference_increment = log(q if outcome else 1-q)
        contradiction = ((p >= self.CONFIDENT and not outcome)
                         or (p <= 1-self.CONFIDENT and outcome))
        self._belief.observe(features, outcome)
        self._model_log_score += model_increment
        self._reference_log_score += reference_increment
        self._confident_contradictions += int(contradiction)
        self._positives += int(outcome)

    def fit_status(self) -> str:
        if not self._audit_valid:
            return "EVIDENCE_REAUDIT_REQUIRED"
        if (self.observations >= self.MIN_OBSERVATIONS
                and self._confident_contradictions >= self.MIN_CONFIDENT_CONTRADICTIONS
                and self._model_log_score - self._reference_log_score < self.REQUIRED_LOG_BF):
            return "MODEL_FIT_MISMATCH_SUSPECTED"
        if self.observations < self.MIN_OBSERVATIONS:
            return "INSUFFICIENT_FIT_EVIDENCE"
        return "NO_MISMATCH_DETECTED_NOT_CERTIFIED"

    def define(self, *, min_mass: float = 0.6) -> ConceptDefinition:
        candidate = self._belief.define(min_mass=min_mass)
        status = self.fit_status()
        if status in {"MODEL_FIT_MISMATCH_SUSPECTED", "EVIDENCE_REAUDIT_REQUIRED",
                      "INSUFFICIENT_FIT_EVIDENCE"}:
            # The ranking of in-class hypotheses may still be sharp, but must
            # not be surfaced as a reliable explanation of the world.
            return replace(candidate, status=status, conditions=())
        return candidate

    def explain(self) -> str:
        """Readable *uncertainty* explanation; not free-form language understanding."""
        status = self.fit_status()
        name = self._belief.concept_name
        if status == "MODEL_FIT_MISMATCH_SUSPECTED":
            return (f"I cannot justify my definition of {name}: my current model "
                    "has been contradicted repeatedly. I need to verify the "
                    "observations or consider a broader explanation.")
        if status == "EVIDENCE_REAUDIT_REQUIRED":
            return (f"My belief about {name} was corrected, but its previous "
                    "reliability score is no longer valid. It needs fresh validation.")
        if status == "INSUFFICIENT_FIT_EVIDENCE":
            return f"I need more reliable observations before defining {name}."
        return self.define().in_words()

    def predict_probability(self, features: tuple[bool, ...]) -> float:
        """In-class probability for diagnostics only, not reliability-adjusted."""
        return self._belief.predict_probability(features)

    def predict(self, features: tuple[bool, ...]) -> bool | None:
        self._belief._check(features)
        if self.fit_status() in {"MODEL_FIT_MISMATCH_SUSPECTED", "EVIDENCE_REAUDIT_REQUIRED"}:
            return None  # No unsupported, highly confident predictions.
        return self._belief.predict(features)

    def next_action(self) -> str:
        status = self.fit_status()
        if status == "MODEL_FIT_MISMATCH_SUSPECTED":
            return "REQUEST_BROADER_MODEL_AND_VERIFY_FEEDBACK"
        if status == "EVIDENCE_REAUDIT_REQUIRED":
            return "REBUILD_DIAGNOSTIC_WITH_VERIFIED_EVIDENCE"
        return "COLLECT_INFORMATIVE_OBSERVATION"

    def ask_next(self, candidates: tuple[tuple[bool, ...], ...]) -> tuple[bool, ...]:
        if self.fit_status() in {"MODEL_FIT_MISMATCH_SUSPECTED", "EVIDENCE_REAUDIT_REQUIRED"}:
            raise RuntimeError("CURRENT_HYPOTHESIS_CLASS_NOT_TRUSTWORTHY_FOR_ACTIVE_QUERY")
        return self._belief.ask_next(candidates)

    def correct(self, features: tuple[bool, ...], *, old_outcome: bool,
                new_outcome: bool) -> None:
        """Revise beliefs, but invalidate streaming fit diagnostics.

        Without stored ordered observations it is impossible to recompute
        an exact historical *prequential* score. So correction does not
        silently preserve a now-obsolete reliability claim.
        """
        self._belief.correct(features, old_outcome=old_outcome,
                             new_outcome=new_outcome)
        self._audit_valid = False
        self._corrections += 1

    def state_summary(self) -> dict:
        return {
            "concept": self._belief.concept_name,
            "observations": self.observations,
            "hypotheses": self.hypothesis_count,
            "scalar_belief_slots": self.hypothesis_count,
            "monitor_scalar_slots": 6,
            "stored_raw_examples": 0,
            "fit_status": self.fit_status(),
            "model_minus_baseline_log_score": round(
                self._model_log_score - self._reference_log_score, 6),
            "confident_contradictions": self._confident_contradictions,
            "within_class_best_hypothesis_mass": self._belief.define().hypothesis_mass,
            "prequential_diagnostic_is_a_heuristic_not_proof": True,
        }

    def export_belief(self) -> dict:
        return {
            "format": self.FORMAT,
            "belief": self._belief.export_belief(),
            "positive_observations": self._positives,
            "model_log_score": self._model_log_score,
            "reference_log_score": self._reference_log_score,
            "confident_contradictions": self._confident_contradictions,
            "audit_valid": self._audit_valid,
            "corrections": self._corrections,
        }

    @classmethod
    def from_belief(cls, state: dict) -> "GuardedConceptBelief":
        required = {"format", "belief", "positive_observations", "model_log_score",
                    "reference_log_score", "confident_contradictions",
                    "audit_valid", "corrections"}
        if not isinstance(state, dict) or set(state) != required or state["format"] != cls.FORMAT:
            raise ValueError("INVALID_GUARDED_BELIEF_SCHEMA")
        belief = ConceptBelief.from_belief(state["belief"])
        n = belief.observations
        for key in ("positive_observations", "confident_contradictions", "corrections"):
            v = state[key]
            if type(v) is not int or not 0 <= v <= n:
                raise ValueError("INVALID_GUARDED_BELIEF_COUNTER")
        if (state["positive_observations"] > n
                or state["confident_contradictions"] > n
                or (state["corrections"] > 0 and state["audit_valid"])):
            raise ValueError("GUARDED_BELIEF_INCONSISTENT_COUNTS")
        if type(state["audit_valid"]) is not bool:
            raise ValueError("INVALID_AUDIT_STATE")
        for key in ("model_log_score", "reference_log_score"):
            v = state[key]
            if type(v) not in (float, int) or not isfinite(v) or v > 0:
                raise ValueError("INVALID_PREQUENTIAL_LOG_SCORE")
        if n == 0 and (state["model_log_score"] != 0 or state["reference_log_score"] != 0):
            raise ValueError("NONZERO_EVIDENCE_WITH_NO_OBSERVATIONS")
        o = cls(belief.concept_name, belief.feature_names,
                max_conditions=belief.max_conditions, noise=belief.noise,
                complexity_penalty=belief.complexity_penalty)
        o._belief = belief
        o._positives = state["positive_observations"]
        o._model_log_score = float(state["model_log_score"])
        o._reference_log_score = float(state["reference_log_score"])
        o._confident_contradictions = state["confident_contradictions"]
        o._audit_valid = state["audit_valid"]
        o._corrections = state["corrections"]
        return o
