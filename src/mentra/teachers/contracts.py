"""Typed contracts for evidence-bounded Mentra teacher decisions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Protocol


class ConceptStatus(IntEnum):
    UNKNOWN = 0
    INTRODUCED = 1
    ATTEMPTED = 2
    GUIDED = 3
    INDEPENDENT = 4
    TRANSFER_VERIFIED = 5
    RETENTION_VERIFIED = 6


class AssistanceLevel(str, Enum):
    NONE = "none"
    HINT = "hint"
    EXPLANATION = "explanation"


class ErrorKind(str, Enum):
    MISSING_PREREQUISITE = "missing_prerequisite"
    CONCEPT_CONFUSION = "concept_confusion"
    PROCEDURAL = "procedural"
    FORMAT = "format"
    UNKNOWN = "unknown"


class VerifierKind(str, Enum):
    CURRICULUM_ANSWER_KEY = "curriculum_answer_key"
    DETERMINISTIC = "deterministic_verifier"
    INDEPENDENT_REVIEW = "independent_review"


class TeachingAction(str, Enum):
    INTRODUCE_CONCEPT = "introduce_concept"
    TEACH_PREREQUISITE = "teach_prerequisite"
    GUIDED_PRACTICE = "guided_practice"
    GIVE_HINT = "give_hint"
    CHANGE_EXPLANATION = "change_explanation"
    INDEPENDENT_ATTEMPT = "independent_attempt"
    ASSESS_TRANSFER = "assess_transfer"
    ASSESS_RETENTION = "assess_retention"
    REQUEST_WEIGHT_UPDATE = "request_weight_update"
    ADVANCE = "advance"


class TeachingStrategy(str, Enum):
    NONE = "none"
    WORKED_EXAMPLE = "worked_example"
    FAMILIAR_ASSOCIATION = "familiar_association"
    SYMBOLIC_ILLUSTRATION = "symbolic_illustration"
    SCAFFOLDED_PRACTICE = "scaffolded_practice"
    HINT = "hint"
    ALTERNATIVE_EXPLANATION = "alternative_explanation"
    INDEPENDENT_PRACTICE = "independent_practice"
    TRANSFER_PROBE = "transfer_probe"
    RETENTION_PROBE = "retention_probe"


class IllustrationMode(str, Enum):
    NONE = "none"
    SYMBOLIC = "symbolic"
    FAMILIAR_ASSOCIATION = "familiar_association"


@dataclass(frozen=True)
class ConceptObjective:
    """Curriculum-owned goal and immutable progression requirements for one concept."""

    concept_id: str
    learning_goal: str
    prerequisites: tuple[str, ...] = ()
    prerequisite_status: ConceptStatus = ConceptStatus.TRANSFER_VERIFIED
    mastery_status: ConceptStatus = ConceptStatus.RETENTION_VERIFIED
    mastery_criteria: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.concept_id.strip() or not self.learning_goal.strip():
            raise ValueError("concept objectives require an ID and learning goal")
        if any(not isinstance(item, str) or not item.strip() for item in self.prerequisites):
            raise ValueError("prerequisite IDs must be non-empty strings")
        if len(set(self.prerequisites)) != len(self.prerequisites) or self.concept_id in self.prerequisites:
            raise ValueError("concept prerequisites must be unique and cannot include the concept itself")
        if self.prerequisite_status < ConceptStatus.INDEPENDENT:
            raise ValueError("prerequisite status must require independent evidence")
        if self.mastery_status < ConceptStatus.INDEPENDENT:
            raise ValueError("mastery status must require independent evidence")
        if len(set(self.mastery_criteria)) != len(self.mastery_criteria):
            raise ValueError("mastery criteria must be unique")


@dataclass(frozen=True)
class ConceptEvidence:
    """Observed learner evidence for one concept; exposure alone is not mastery."""

    concept_id: str
    status: ConceptStatus = ConceptStatus.UNKNOWN
    attempts: int = 0
    guided_attempts: int = 0
    independent_attempts: int = 0
    transfer_passes: int = 0
    retention_passes: int = 0
    association_ids: tuple[str, ...] = ()
    observed_errors: tuple[ErrorKind, ...] = ()

    def __post_init__(self) -> None:
        if not self.concept_id.strip():
            raise ValueError("concept evidence requires a concept ID")
        counts = (
            self.attempts, self.guided_attempts, self.independent_attempts,
            self.transfer_passes, self.retention_passes,
        )
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in counts):
            raise ValueError("evidence counts must be non-negative integers")
        if any(not isinstance(item, str) or not item.strip() for item in self.association_ids):
            raise ValueError("association IDs must be non-empty strings")
        if len(set(self.association_ids)) != len(self.association_ids):
            raise ValueError("association IDs must be unique")
        if self.guided_attempts > self.attempts or self.independent_attempts > self.attempts:
            raise ValueError("guided and independent attempts cannot exceed total attempts")
        if self.status >= ConceptStatus.ATTEMPTED and self.attempts < 1:
            raise ValueError("attempted status requires recorded attempt evidence")
        if self.status is ConceptStatus.GUIDED and self.guided_attempts < 1:
            raise ValueError("guided status requires recorded guided-attempt evidence")
        if self.status >= ConceptStatus.INDEPENDENT and self.independent_attempts < 1:
            raise ValueError("independent status requires independent-attempt evidence")
        if self.status >= ConceptStatus.TRANSFER_VERIFIED and self.transfer_passes < 1:
            raise ValueError("transfer status requires a recorded transfer pass")
        if self.status >= ConceptStatus.RETENTION_VERIFIED and self.retention_passes < 1:
            raise ValueError("retention status requires a recorded retention pass")


@dataclass(frozen=True)
class LearnerProfile:
    """Evidence-backed concept states and links to previously demonstrated knowledge."""

    concepts: tuple[ConceptEvidence, ...] = ()

    def __post_init__(self) -> None:
        if any(not isinstance(item, ConceptEvidence) for item in self.concepts):
            raise ValueError("learner profile requires typed concept evidence")
        ids = [item.concept_id for item in self.concepts]
        if len(set(ids)) != len(ids):
            raise ValueError("learner profile contains duplicate concept evidence")

    def evidence_for(self, concept_id: str) -> ConceptEvidence:
        return next((item for item in self.concepts if item.concept_id == concept_id), ConceptEvidence(concept_id))

    def status(self, concept_id: str) -> ConceptStatus:
        return self.evidence_for(concept_id).status

    def demonstrated_associations(self, concept_id: str) -> tuple[str, ...]:
        evidence = self.evidence_for(concept_id)
        return tuple(
            association_id for association_id in evidence.association_ids
            if self.status(association_id) >= ConceptStatus.INDEPENDENT
        )


@dataclass(frozen=True)
class CurriculumContext:
    """The active curriculum objective and its complete prerequisite graph."""

    objectives: tuple[ConceptObjective, ...]
    active_concept_id: str

    def __post_init__(self) -> None:
        by_id = {item.concept_id: item for item in self.objectives}
        if len(by_id) != len(self.objectives):
            raise ValueError("curriculum contains duplicate concept IDs")
        if self.active_concept_id not in by_id:
            raise ValueError("active concept is missing from the curriculum")
        for objective in self.objectives:
            if any(item not in by_id for item in objective.prerequisites):
                raise ValueError(f"unknown prerequisite in concept {objective.concept_id}")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(concept_id: str) -> None:
            if concept_id in visiting:
                raise ValueError("curriculum prerequisite graph contains a cycle")
            if concept_id in visited:
                return
            visiting.add(concept_id)
            for prerequisite in by_id[concept_id].prerequisites:
                visit(prerequisite)
            visiting.remove(concept_id)
            visited.add(concept_id)

        for concept_id in by_id:
            visit(concept_id)

    def objective_for(self, concept_id: str) -> ConceptObjective:
        return next(item for item in self.objectives if item.concept_id == concept_id)

    def ancestors(self, concept_id: str) -> frozenset[str]:
        result: set[str] = set()

        def collect(current: str) -> None:
            for prerequisite in self.objective_for(current).prerequisites:
                if prerequisite not in result:
                    result.add(prerequisite)
                    collect(prerequisite)

        collect(concept_id)
        return frozenset(result)

    def required_status_for(self, concept_id: str, descendant_id: str) -> ConceptStatus | None:
        descendant = self.objective_for(descendant_id)
        if concept_id in descendant.prerequisites:
            return descendant.prerequisite_status
        for prerequisite in descendant.prerequisites:
            required = self.required_status_for(concept_id, prerequisite)
            if required is not None:
                return required
        return None

    def deepest_missing_prerequisite(self, profile: LearnerProfile) -> str | None:
        def find_missing(concept_id: str) -> str | None:
            objective = self.objective_for(concept_id)
            for prerequisite in objective.prerequisites:
                if profile.status(prerequisite) < objective.prerequisite_status:
                    return find_missing(prerequisite) or prerequisite
            return None

        return find_missing(self.active_concept_id)


@dataclass(frozen=True)
class StudentResponse:
    """Evaluation summary; the raw student answer is deliberately not a training target."""

    concept_id: str
    correct: bool
    assistance: AssistanceLevel
    attempt_number: int
    error_kind: ErrorKind = ErrorKind.UNKNOWN
    missing_prerequisite_id: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.concept_id.strip()
            or not isinstance(self.attempt_number, int)
            or isinstance(self.attempt_number, bool)
            or self.attempt_number < 1
            or not isinstance(self.correct, bool)
        ):
            raise ValueError("student responses require a concept ID, boolean result and positive attempt number")
        if not isinstance(self.assistance, AssistanceLevel):
            raise ValueError("student response requires typed assistance")
        if self.missing_prerequisite_id and self.error_kind is not ErrorKind.MISSING_PREREQUISITE:
            raise ValueError("a missing prerequisite reference requires the matching error kind")


@dataclass(frozen=True)
class VerifiedTeachingTarget:
    """A training target backed by a curriculum key or an independent verifier."""

    target_id: str
    concept_id: str
    source_ref: str
    verifier: VerifierKind

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.target_id, self.concept_id, self.source_ref)):
            raise ValueError("verified targets require an ID, concept and source reference")
        if not isinstance(self.verifier, VerifierKind):
            raise ValueError("verified targets require an approved verifier kind")


@dataclass(frozen=True)
class TeacherContext:
    curriculum: CurriculumContext
    learner: LearnerProfile
    latest_response: StudentResponse | None = None
    pending_verified_targets: tuple[VerifiedTeachingTarget, ...] = ()
    min_targets_per_update: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.curriculum, CurriculumContext) or not isinstance(self.learner, LearnerProfile):
            raise ValueError("teacher context requires typed curriculum and learner profile inputs")
        if self.latest_response is not None and not isinstance(self.latest_response, StudentResponse):
            raise ValueError("latest response must use the StudentResponse contract")
        if any(not isinstance(item, VerifiedTeachingTarget) for item in self.pending_verified_targets):
            raise ValueError("pending targets must use the VerifiedTeachingTarget contract")
        if (
            not isinstance(self.min_targets_per_update, int)
            or isinstance(self.min_targets_per_update, bool)
            or self.min_targets_per_update < 1
        ):
            raise ValueError("weight-update threshold must be a positive integer")
        target_scope = self.curriculum.ancestors(self.curriculum.active_concept_id) | {
            self.curriculum.active_concept_id
        }
        if self.latest_response and self.latest_response.concept_id not in target_scope:
            raise ValueError("latest response is outside the active curriculum path")
        if self.latest_response and self.latest_response.missing_prerequisite_id:
            response_ancestors = self.curriculum.ancestors(self.latest_response.concept_id)
            if self.latest_response.missing_prerequisite_id not in response_ancestors:
                raise ValueError("reported missing prerequisite is not a prerequisite of the response concept")
        ids = [item.target_id for item in self.pending_verified_targets]
        if len(set(ids)) != len(ids):
            raise ValueError("pending verified target IDs must be unique")
        if any(item.concept_id not in target_scope for item in self.pending_verified_targets):
            raise ValueError("verified target is outside the active curriculum path")
        if len({item.concept_id for item in self.pending_verified_targets}) > 1:
            raise ValueError("one pending micro-sequence may target only one concept")


@dataclass(frozen=True)
class TeachingDecision:
    objective_id: str
    action: TeachingAction
    target_concept_id: str
    strategy: TeachingStrategy
    illustration_mode: IllustrationMode
    association_ids: tuple[str, ...]
    instructional_brief: str
    rationale: str
    update_target_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (
            self.objective_id, self.target_concept_id, self.instructional_brief, self.rationale
        )):
            raise ValueError("teaching decisions require objective, target, brief and rationale")
        if not isinstance(self.action, TeachingAction) or not isinstance(self.strategy, TeachingStrategy):
            raise ValueError("teaching decisions require typed action and strategy values")
        if not isinstance(self.illustration_mode, IllustrationMode):
            raise ValueError("teaching decisions require a typed illustration mode")
        if any(not isinstance(item, str) or not item.strip() for item in self.association_ids):
            raise ValueError("decision association IDs must be non-empty strings")
        if any(not isinstance(item, str) or not item.strip() for item in self.update_target_ids):
            raise ValueError("weight-update target IDs must be non-empty strings")
        if len(set(self.association_ids)) != len(self.association_ids):
            raise ValueError("decision association IDs must be unique")
        if len(set(self.update_target_ids)) != len(self.update_target_ids):
            raise ValueError("weight-update target IDs must be unique")


class TeacherAdapter(Protocol):
    """Provider-neutral interface for a teacher that proposes its next instructional action."""

    def propose(self, context: TeacherContext) -> TeachingDecision: ...
