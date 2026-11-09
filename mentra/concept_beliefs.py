"""Evidence-updated, bounded concept beliefs rather than an example library.

Research-only hypothesis space: a concept is provisionally explained as a
short conjunction of binary, externally grounded observable properties.
No raw observation, string, object identifier, or example index is retained.
This does not demonstrate unsupervised meaning, natural language competence,
or zero-forgetting continual learning. CPU / standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import exp, log, isfinite


def _check_features(values: tuple[bool, ...], count: int) -> None:
    if not isinstance(values, tuple) or len(values) != count:
        raise ValueError("FEATURE_VECTOR_WRONG_SHAPE")
    if any(type(value) is not bool for value in values):
        raise TypeError("FEATURES_MUST_BE_OBSERVED_BOOLEANS")


@dataclass(frozen=True)
class Predicate:
    index: int
    value: bool


@dataclass(frozen=True)
class Hypothesis:
    predicates: tuple[Predicate, ...]

    def applies(self, values: tuple[bool, ...]) -> bool:
        return all(values[p.index] == p.value for p in self.predicates)


@dataclass(frozen=True)
class ConceptDefinition:
    concept_name: str
    conditions: tuple[tuple[str, bool], ...]
    hypothesis_mass: float
    observations: int
    status: str

    def in_words(self) -> str:
        if self.status != "PROVISIONAL_DEFINITION":
            return f"I cannot yet define {self.concept_name} with enough confidence."
        if not self.conditions:
            condition = "no specific observable conditions"
        else:
            condition = " and ".join(
                feature.replace("_", " ") if present
                else f"not {feature.replace('_', ' ')}"
                for feature, present in self.conditions
            )
        return (f"My current hypothesis: {self.concept_name} applies when "
                f"{condition}. This remains testable and revisable.")


class ConceptBelief:
    """Bayesian finite-hypothesis updater with bounded knowledge state.

    A posterior distribution over possible property combinations is learned
    incrementally; we *do not* store observation examples. Deliberately no
    hidden access to world-label-generating rules. The only supervision is
    the observed binary outcome, from a trusted feedback source.
    """

    def __init__(self, concept_name: str, feature_names: tuple[str, ...], *,
                 max_conditions: int = 3, noise: float = 0.04,
                 complexity_penalty: float = 0.5):
        if type(concept_name) is not str or not concept_name.strip():
            raise ValueError("CONCEPT_NAME_REQUIRED")
        if (not isinstance(feature_names, tuple) or
                not 2 <= len(feature_names) <= 8 or
                any(type(x) is not str or not x.isidentifier() for x in feature_names)
                or len(set(feature_names)) != len(feature_names)):
            raise ValueError("INVALID_GROUNDED_FEATURE_SCHEMA")
        if type(max_conditions) is not int or not 1 <= max_conditions <= 3:
            raise ValueError("INVALID_CONCEPT_COMPLEXITY")
        if type(noise) is not float or not 0 < noise < 0.5:
            raise ValueError("INVALID_OBSERVATION_NOISE")
        if not 0 <= complexity_penalty <= 5:
            raise ValueError("INVALID_COMPLEXITY_PENALTY")
        self.concept_name = concept_name
        self.feature_names = feature_names
        self.noise = noise
        self.max_conditions = max_conditions
        self.complexity_penalty = float(complexity_penalty)
        self._observations = 0
        hypotheses: list[Hypothesis] = [Hypothesis(())]
        for n in range(1, min(max_conditions, len(feature_names)) + 1):
            for indices in combinations(range(len(feature_names)), n):
                for states in product((False, True), repeat=n):
                    hypotheses.append(Hypothesis(tuple(Predicate(i, state)
                                                       for i, state in zip(indices, states))))
        self._hypotheses = tuple(hypotheses)
        self._scores = [-complexity_penalty * len(h.predicates)
                        for h in self._hypotheses]
        self._log_agree = log(1.0 - noise)
        self._log_disagree = log(noise)

    @property
    def observations(self) -> int:
        return self._observations

    @property
    def hypothesis_count(self) -> int:
        return len(self._hypotheses)

    def _check(self, features: tuple[bool, ...], outcome: bool | None = None) -> None:
        _check_features(features, len(self.feature_names))
        if outcome is not None and type(outcome) is not bool:
            raise TypeError("OUTCOME_MUST_BE_BOOLEAN")

    def observe(self, features: tuple[bool, ...], outcome: bool) -> None:
        self._check(features, outcome)
        if type(outcome) is not bool:
            raise TypeError("OUTCOME_MUST_BE_BOOLEAN")
        for i, h in enumerate(self._hypotheses):
            self._scores[i] += (self._log_agree if h.applies(features) == outcome
                                else self._log_disagree)
        self._observations += 1

    def correct(self, features: tuple[bool, ...], *, old_outcome: bool,
                new_outcome: bool) -> None:
        """Trusted teacher corrects one previous label without storing examples.

        The caller must verify that this observation was previously supplied;
        in a storage-free learner that cannot be independently established.
        """
        self._check(features)
        if type(old_outcome) is not bool or type(new_outcome) is not bool:
            raise TypeError("CORRECTION_LABELS_MUST_BE_BOOLEAN")
        if self._observations == 0 or old_outcome == new_outcome:
            raise ValueError("INVALID_OR_UNNEEDED_CORRECTION")
        for i, h in enumerate(self._hypotheses):
            match = h.applies(features)
            old = self._log_agree if match == old_outcome else self._log_disagree
            new = self._log_agree if match == new_outcome else self._log_disagree
            self._scores[i] += new - old
        # One corrected observation, not a new observation.

    def _posterior(self) -> tuple[float, ...]:
        high = max(self._scores)
        values = [exp(x-high) for x in self._scores]
        denominator = sum(values)
        return tuple(v/denominator for v in values)

    def predict_probability(self, features: tuple[bool, ...]) -> float:
        self._check(features)
        posterior = self._posterior()
        mass = sum(w for w, hypothesis in zip(posterior, self._hypotheses)
                   if hypothesis.applies(features))
        return self.noise + (1-2*self.noise)*mass

    def predict(self, features: tuple[bool, ...]) -> bool | None:
        p = self.predict_probability(features)
        if abs(p-0.5) < 0.1:
            return None  # Abstain on ambiguous evidence.
        return p > 0.5

    def define(self, *, min_mass: float = 0.6) -> ConceptDefinition:
        if not 0 < min_mass <= 1:
            raise ValueError("INVALID_CONFIDENCE_THRESHOLD")
        posterior = self._posterior()
        best = max(range(len(posterior)), key=lambda i: posterior[i])
        rule = self._hypotheses[best]
        status = ("PROVISIONAL_DEFINITION" if self._observations > 0 and
                  posterior[best] >= min_mass else "INSUFFICIENT_EVIDENCE")
        return ConceptDefinition(
            concept_name=self.concept_name,
            conditions=tuple((self.feature_names[p.index], p.value)
                             for p in rule.predicates),
            hypothesis_mass=posterior[best],
            observations=self._observations,
            status=status,
        )

    def minimum_counterfactual(self, features: tuple[bool, ...]) -> tuple[tuple[str, bool], ...] | None:
        """Smallest observable intervention changing the current MAP concept.

        This is a hypothesis-based explanation, not a proven causal claim.
        """
        self._check(features)
        if self.define().status != "PROVISIONAL_DEFINITION":
            return None
        posterior = self._posterior()
        best = max(range(len(posterior)), key=lambda i: posterior[i])
        rule = self._hypotheses[best]
        base = rule.applies(features)
        for n in range(1, len(features)+1):
            for indices in combinations(range(len(features)), n):
                altered = list(features)
                for i in indices:
                    altered[i] = not altered[i]
                if rule.applies(tuple(altered)) != base:
                    return tuple((self.feature_names[i], altered[i]) for i in indices)
        return None

    def ask_next(self, candidates: tuple[tuple[bool, ...], ...]) -> tuple[bool, ...]:
        """Ask the teacher for the outcome of the maximally informative case.

        With a fixed observation-noise likelihood, maximising binary outcome
        entropy maximises expected information gained about the hypothesis.
        Caller owns the observation pool and removes previously seen cases;
        no example IDs are stored by the learner.
        """
        if not isinstance(candidates, tuple) or not candidates:
            raise ValueError("EMPTY_QUERY_CANDIDATE_POOL")
        if len(set(candidates)) != len(candidates):
            raise ValueError("REPEATED_QUERY_CANDIDATES")
        for x in candidates:
            self._check(x)
        # Deterministic tie-breaking independent of teacher labels.
        return max(candidates, key=lambda x: (
            self.predict_probability(x)*(1-self.predict_probability(x)),
            tuple(int(value) for value in x)))

    def export_belief(self) -> dict:
        """JSON-safe learned *beliefs*, never raw observations or labels."""
        return {
            "format": "CONCEPT_BELIEF_V1",
            "concept": self.concept_name,
            "features": list(self.feature_names),
            "max_conditions": self.max_conditions,
            "noise": self.noise,
            "complexity_penalty": self.complexity_penalty,
            "observations": self._observations,
            "log_scores": list(self._scores),
        }

    @classmethod
    def from_belief(cls, payload: dict) -> "ConceptBelief":
        """Strict untrusted-data validation; does not execute arbitrary data."""
        required = {"format", "concept", "features", "max_conditions",
                    "noise", "complexity_penalty", "observations", "log_scores"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("INVALID_BELIEF_STATE_SCHEMA")
        if payload["format"] != "CONCEPT_BELIEF_V1":
            raise ValueError("INCOMPATIBLE_BELIEF_VERSION")
        obj = cls(payload["concept"], tuple(payload["features"]),
                  max_conditions=payload["max_conditions"],
                  noise=payload["noise"],
                  complexity_penalty=payload["complexity_penalty"])
        count = payload["observations"]
        scores = payload["log_scores"]
        if type(count) is not int or count < 0 or not isinstance(scores, list) \
                or len(scores) != obj.hypothesis_count:
            raise ValueError("INVALID_BELIEF_STATE_SIZE")
        if any(type(x) not in (float, int) or not isfinite(x) for x in scores):
            raise ValueError("INVALID_BELIEF_SCORE")
        obj._scores = [float(x) for x in scores]
        obj._observations = count
        return obj

    def state_summary(self) -> dict:
        """Fixed-size compressed belief metadata; never the raw examples."""
        return {
            "concept": self.concept_name,
            "observations": self.observations,
            "candidate_hypotheses": self.hypothesis_count,
            "scalar_belief_slots": len(self._scores),
            "stored_raw_examples": 0,
            "best_hypothesis_probability": round(max(self._posterior()), 8),
        }
