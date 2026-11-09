"""Compose a *new* target concept from frozen, previously learned concepts.

CPU-only symbolic prototype. No raw example history, optimizer, LLM, or
teacher-answer oracle. Each candidate asks whether one previous concept,
together with one observable property, can explain fresh labeled outcomes.

The target learner is not told which previous concept or property matters.
It accepts a definition ONLY if all fully supported candidate explanations
make the same predictions over the finite Boolean feature universe. This is a
synthetic identifiability gate, not a scalable real-world understanding test.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

from mentra.concept_beliefs import _check_features
from mentra.concept_composition import EvolvingConcept, StreamingConceptComposer


def _fingerprint(payload: dict) -> str:
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


class FrozenSource:
    """Only the inference interface of a source is exposed to new tasks.

    Source observations and labels remain in the source's compact counts; no
    source gradients/updates or old examples reach the target learner.
    """
    def __init__(self, learned: EvolvingConcept):
        if not isinstance(learned, EvolvingConcept):
            raise TypeError("SOURCE_MUST_BE_LEARNED_EVOLVING_CONCEPT")
        state = learned.export_belief()
        self._source = EvolvingConcept.from_belief(deepcopy(state))
        status = self._source.define()["status"]
        if status not in ("PROVISIONAL_COMPOSED_DEFINITION", "PROVISIONAL_DEFINITION"):
            raise ValueError("UNSUPPORTED_OR_UNRELIABLE_SOURCE_CONCEPT")
        self.name = self._source._composer.name
        self.features = self._source._composer.feature_names
        self._snapshot = deepcopy(state)
        self.fingerprint = _fingerprint(self._snapshot)

    def predict(self, raw: tuple[bool, ...]) -> bool:
        _check_features(raw, len(self.features))
        result = self._source.predict(raw)
        if type(result) is not bool:
            raise RuntimeError("FROZEN_SOURCE_CANNOT_PREDICT")
        return result

    def verify_unchanged(self) -> None:
        if _fingerprint(self._source.export_belief()) != self.fingerprint:
            raise RuntimeError("SOURCE_CONCEPT_WAS_MUTATED")

    def state(self) -> dict:
        self.verify_unchanged()
        return deepcopy(self._snapshot)


@dataclass(frozen=True)
class ReuseDefinition:
    source_concept: str
    source_sha256: str
    accompanying_feature: str
    hypothesis: dict
    observations: int


class ConceptReuseLearner:
    """Learn target predicates by automatic selection among frozen sources.

    No target labels are used to select a source *ahead of observations*.
    Retain small sufficient statistics for every proposed (source, feature)
    pairing. Storage is independent of the number of examples received.
    """
    FORMAT = "MENTRA_CONCEPT_REUSE_AGGREGATES_V1"

    def __init__(self, name: str, sources: tuple[FrozenSource, ...], *,
                 min_observations: int = 16, min_cell_support: int = 2):
        if type(name) is not str or not name.isidentifier():
            raise ValueError("INVALID_NEW_CONCEPT_NAME")
        if not isinstance(sources, tuple) or not 1 <= len(sources) <= 6 or not all(
                isinstance(s, FrozenSource) for s in sources):
            raise ValueError("INVALID_SOURCE_SET")
        feature_names = sources[0].features
        if (any(s.features != feature_names for s in sources)
                or len(set(s.name for s in sources)) != len(sources)
                or name in {s.name for s in sources}):
            raise ValueError("INCOMPATIBLE_OR_RECURSIVE_SOURCE_SET")
        self.name = name
        self.feature_names = feature_names
        self.sources = tuple(sorted(sources, key=lambda s: s.name))
        self.observations = 0
        self._candidates = {
            (s.name, i): StreamingConceptComposer(
                name, (f"{s.name}_concept", f"{feature_names[i]}_property"),
                max_arity=2, min_context_support=min_cell_support,
                min_observations=min_observations)
            for s in self.sources for i in range(len(feature_names))
        }

    def observe(self, raw: tuple[bool, ...], label: bool) -> None:
        _check_features(raw, len(self.feature_names))
        if type(label) is not bool:
            raise TypeError("TEACHER_OUTCOME_MUST_BE_BOOLEAN")
        # Validate every frozen dependency before updating ANY counters.
        for source in self.sources:
            source.verify_unchanged()
        derived = {source.name: source.predict(raw) for source in self.sources}
        for (name, feature), candidate in self._candidates.items():
            candidate.observe((derived[name], raw[feature]), label)
        self.observations += 1

    def _viable(self):
        sources = {source.name: source for source in self.sources}
        found = []
        for (name, i), candidate in self._candidates.items():
            rule = candidate.candidate()
            if rule is not None:
                found.append((sources[name], i, rule))
        return found

    def _selected(self):
        for source in self.sources:
            source.verify_unchanged()
        if hasattr(self, "_cached_selection") and self._cached_selection[0] == self.observations:
            return self._cached_selection[1]
        viable = self._viable()
        if not viable:
            result = (None, "INSUFFICIENT_OR_CONFLICTING_REUSE_EVIDENCE")
            self._cached_selection = (self.observations, result)
            return result
        # Ask whether ALL currently evidence-consistent expressions agree over
        # *unlabeled* input space. None of these are teacher target outcomes.
        signature = None
        for source, i, rule in viable:
            behavior = tuple(rule.predict((source.predict(raw), raw[i]))
                             for raw in product((False, True),
                                                repeat=len(self.feature_names)))
            if signature is None:
                signature = behavior
            elif signature != behavior:
                result = (None, "AMBIGUOUS_COMPETING_REUSE_EXPLANATIONS")
                self._cached_selection = (self.observations, result)
                return result
        result = (min(viable, key=lambda x: (x[2].minimum_cell_support * -1,
                                            len(x[2].clauses), x[0].name, x[1])),
                  "SUPPORTED_REUSE_HYPOTHESIS")
        self._cached_selection = (self.observations, result)
        return result

    def define(self) -> dict:
        winner, status = self._selected()
        if winner is None:
            return {"status": status, "observations": self.observations,
                    "provisional": True}
        source, i, rule = winner
        description = ReuseDefinition(source.name, source.fingerprint,
                                      self.feature_names[i], rule.structure(),
                                      self.observations)
        return {"status": status, "source_concept": description.source_concept,
                "source_sha256": description.source_sha256,
                "accompanying_feature": description.accompanying_feature,
                "hypothesis": description.hypothesis,
                "observations": description.observations,
                "provisional": True}

    def predict(self, raw: tuple[bool, ...]) -> bool | None:
        _check_features(raw, len(self.feature_names))
        winner, _ = self._selected()
        if winner is None:
            return None
        source, i, rule = winner
        return rule.predict((source.predict(raw), raw[i]))

    def correct(self, *_args, **_kwargs):
        """No per-event provenance is stored; historical correction is unsafe."""
        raise RuntimeError("REUSE_CORRECTION_REQUIRES_EXTERNAL_EVENT_PROVENANCE")

    def state_summary(self) -> dict:
        return {"status": self.define()["status"],
                "source_concepts": [s.name for s in self.sources],
                "observations": self.observations,
                "target_candidate_count": len(self._candidates),
                "target_scalar_count_slots": sum(c.scalar_count_slots
                                                 for c in self._candidates.values()),
                "stored_raw_examples": 0,
                "source_versions": {s.name: s.fingerprint for s in self.sources}}

    def export_state(self) -> dict:
        return {"format": self.FORMAT, "name": self.name,
                "sources": [{"name": s.name, "sha256": s.fingerprint,
                             "belief": s.state()} for s in self.sources],
                "candidates": [{"source": name, "feature": i,
                                "state": self._candidates[(name, i)].export_belief()}
                               for name, i in sorted(self._candidates)],
                "observations": self.observations}

    @classmethod
    def from_state(cls, payload: dict) -> "ConceptReuseLearner":
        if (not isinstance(payload, dict) or set(payload) != {
                "format", "name", "sources", "candidates", "observations"} or
                payload["format"] != cls.FORMAT):
            raise ValueError("INVALID_REUSE_SNAPSHOT")
        if not isinstance(payload["sources"], list):
            raise ValueError("INVALID_REUSE_SOURCE_LIST")
        sources = []
        for row in payload["sources"]:
            if not isinstance(row, dict) or set(row) != {"name", "sha256", "belief"}:
                raise ValueError("INVALID_REUSE_SOURCE_RECORD")
            src = FrozenSource(EvolvingConcept.from_belief(row["belief"]))
            if src.name != row["name"] or src.fingerprint != row["sha256"]:
                raise ValueError("REUSE_SOURCE_FINGERPRINT_MISMATCH")
            sources.append(src)
        if not sources:
            raise ValueError("EMPTY_REUSE_SOURCES")
        if not isinstance(payload["candidates"], list):
            raise ValueError("INVALID_REUSE_CANDIDATE_LIST")
        if len(payload["candidates"]) != len(sources)*len(sources[0].features):
            raise ValueError("INCOMPLETE_REUSE_CANDIDATES")
        first = payload["candidates"][0]
        if not isinstance(first, dict) or set(first) != {"source", "feature", "state"}:
            raise ValueError("INVALID_REUSE_CANDIDATE")
        config = first["state"]
        result = cls(payload["name"], tuple(sources),
                     min_observations=config["min_observations"],
                     min_cell_support=config["min_context_support"])
        n = payload["observations"]
        if type(n) is not int or n < 0:
            raise ValueError("INVALID_REUSE_OBSERVATION_TOTAL")
        observed = set()
        for row in payload["candidates"]:
            if not isinstance(row, dict) or set(row) != {"source", "feature", "state"}:
                raise ValueError("INVALID_REUSE_CANDIDATE")
            key = (row["source"], row["feature"])
            if key not in result._candidates or key in observed:
                raise ValueError("DUPLICATED_OR_UNKNOWN_REUSE_CANDIDATE")
            observed.add(key)
            candidate = StreamingConceptComposer.from_belief(row["state"])
            template = result._candidates[key]
            if (candidate.name != template.name or
                    candidate.feature_names != template.feature_names or
                    candidate.max_arity != 2 or candidate.observations != n or
                    candidate.min_observations != template.min_observations or
                    candidate.min_context_support != template.min_context_support or
                    candidate.corrections != 0 or candidate._revision_requires_recheck):
                raise ValueError("INCONSISTENT_REUSE_CANDIDATE_STATE")
            result._candidates[key] = candidate
        result.observations = n
        return result
