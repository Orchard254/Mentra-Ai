"""Local, fail-closed adapters connecting the V2 model to adaptive lessons.

Only authored TRAIN question/answer pairs are used for practice grading and
verified teaching targets. This adapter deliberately cannot certify transfer,
retention or curriculum mastery.
"""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from ..artifacts.checkpoints import file_sha256
from ..artifacts.language import load
from ..curriculum.planner import accepted
from ..data.academy import AcademyCorpus
from ..inference.language import generate
from ..tokenization.bpe import ByteBPE
from ..training.language import LanguageOptions
from ..training.teacher_updates import NativeTeacherMicroTrainer
from ..teachers import TeacherDecisionEngine
from ..orchestration.runner import (
    EvaluationResult,
    InstructionalMaterial,
    LessonRunner,
    MicroTrainer,
    ProgressionVerifier,
)
from ..teachers.contracts import (
    AssistanceLevel,
    ConceptEvidence,
    ConceptStatus,
    ErrorKind,
    LearnerProfile,
    StudentResponse,
    TeachingAction,
    TeachingDecision,
    TeacherContext,
    VerifiedTeachingTarget,
    VerifierKind,
)


class CandidateCheckpointPort(Protocol):
    @property
    def checkpoint_path(self) -> Path | None: ...


class NativeCheckpointResolver:
    """Resolve only the accepted checkpoint or the active trainer's candidate."""

    def __init__(self, ledger: str | Path, trainer: CandidateCheckpointPort) -> None:
        self.ledger = Path(ledger)
        self.trainer = trainer

    def resolve(self, checkpoint_sha256: str) -> Path:
        record = accepted(self.ledger)
        if record["checkpoint_sha256"] == checkpoint_sha256:
            path = Path(record["checkpoint"])
        else:
            candidate = self.trainer.checkpoint_path
            if candidate is None or file_sha256(candidate) != checkpoint_sha256:
                raise ValueError("student requested a checkpoint outside its accepted/candidate lineage")
            path = candidate
        load(path, expected_sha256=checkpoint_sha256)
        return path


class NativeV2Student:
    """Generate an unedited answer from the exact checkpoint supplied by the runner."""

    def __init__(
        self,
        resolver: NativeCheckpointResolver,
        *,
        max_new_tokens: int = 48,
        seed: int = 42,
    ) -> None:
        if not 1 <= max_new_tokens <= 512:
            raise ValueError("student generation budget must be between 1 and 512 tokens")
        self.resolver = resolver
        self.max_new_tokens = max_new_tokens
        self.seed = seed

    def attempt(self, student_id: str, checkpoint_sha256: str, material: InstructionalMaterial) -> str:
        if not student_id.strip():
            raise ValueError("student identity is required")
        checkpoint = self.resolver.resolve(checkpoint_sha256)
        prompt = material.prompt
        if material.content.strip():
            prompt = material.content.strip() + "\n\n" + prompt
        result = generate(
            checkpoint, prompt, max_new_tokens=self.max_new_tokens,
            seed=self.seed, greedy=True,
        )
        return result["continuation"]


def build_verified_target_catalog(
    corpus: AcademyCorpus,
    identities_by_concept: dict[str, tuple[str, ...]],
    stage_by_concept: dict[str, str],
) -> tuple[VerifiedTeachingTarget, ...]:
    """Build immutable verifier records from exact authored TRAIN answer-key rows."""
    targets = []
    for concept_id, identities in identities_by_concept.items():
        for item in corpus.practice(identities, stage_by_concept[concept_id]):
            if item["concept_id"] == concept_id:
                targets.append(VerifiedTeachingTarget(
                    item["id"], concept_id, item["source_id"], VerifierKind.CURRICULUM_ANSWER_KEY,
                ))
    if not targets or len({item.target_id for item in targets}) != len(targets):
        raise ValueError("lesson requires unique authored TRAIN answer-key targets")
    return tuple(targets)


class AuthoredPracticeProvider:
    """Select unique authored TRAIN practice items without exposing their answer key."""

    def __init__(self, corpus: AcademyCorpus, identities_by_concept: dict[str, tuple[str, ...]],
                 stage_by_concept: dict[str, str]) -> None:
        self.corpus = corpus
        self.items: dict[str, list[dict]] = {}
        self.materials: dict[str, list[dict]] = {}
        self._used: set[str] = set()
        for concept_id, identities in identities_by_concept.items():
            stage = stage_by_concept[concept_id]
            rows = corpus.practice(identities, stage)
            rows = [row for row in rows if row["concept_id"] == concept_id]
            if not rows:
                raise ValueError("each lesson concept needs authored TRAIN question/answer pairs")
            self.items[concept_id] = rows
            self.materials[concept_id] = [corpus.materials(identity) for identity in identities]
            if not any(row["explanation"] for row in self.materials[concept_id]):
                raise ValueError("each lesson concept requires an authored explanation section")

    def provide(self, decision: TeachingDecision) -> InstructionalMaterial:
        if decision.action in {TeachingAction.ASSESS_TRANSFER, TeachingAction.ASSESS_RETENTION}:
            raise NotImplementedError(
                "transfer and retention require separate approved probe catalogs; TRAIN practice cannot certify them"
            )
        rows = self.items.get(decision.target_concept_id, [])
        item = next((row for row in rows if row["id"] not in self._used), None)
        if item is None:
            raise RuntimeError("no unused authored TRAIN practice item remains for this concept")
        self._used.add(item["id"])
        content = ""
        sources = self.materials.get(decision.target_concept_id, ())
        explanations = [row["explanation"] for row in sources if row["explanation"]]
        examples = [
            example for row in sources for example in row["examples"]
            if not re.match(r"^(?:question|q|answer|a|worked answer):", example.strip(), re.IGNORECASE)
        ]
        if decision.action is TeachingAction.GIVE_HINT:
            first = explanations[0].split(".")[0].strip() if explanations else ""
            content = "Hint: " + first if first else ""
        elif decision.strategy.value in {"worked_example", "alternative_explanation", "scaffolded_practice"}:
            content = "Lesson explanation: " + " ".join(explanations)
            if decision.strategy.value in {"worked_example", "alternative_explanation"} and examples:
                content += "\nExample: " + examples[len(self._used) % len(examples)]
        return InstructionalMaterial(decision.target_concept_id, item["prompt"], content)


def _normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


class CurriculumAnswerKeyEvaluator:
    """Grade only exact authored answers; never treat free-form guesses as targets."""

    def __init__(self, corpus: AcademyCorpus, identities_by_concept: dict[str, tuple[str, ...]],
                 stage_by_concept: dict[str, str], verified_target_catalog: tuple[VerifiedTeachingTarget, ...]) -> None:
        self.answers: dict[tuple[str, str], dict] = {}
        for concept_id, identities in identities_by_concept.items():
            for item in corpus.practice(identities, stage_by_concept[concept_id]):
                if item["concept_id"] == concept_id:
                    if (concept_id, item["prompt"]) in self.answers:
                        raise ValueError("duplicate authored practice prompt")
                    self.answers[(concept_id, item["prompt"])] = item
        self.target_by_practice = {item.target_id: item for item in verified_target_catalog}
        expected_target_ids = {item["id"] for item in self.answers.values()}
        if (len(self.target_by_practice) != len(verified_target_catalog) or
            set(self.target_by_practice) != expected_target_ids):
            raise ValueError("verified target catalog must exactly match the authored answer-key lesson scope")
        self._attempts: dict[str, int] = {}

    def evaluate(self, decision: TeachingDecision, material: InstructionalMaterial,
                 answer: str, learner: LearnerProfile) -> EvaluationResult:
        if decision.action in {TeachingAction.ASSESS_TRANSFER, TeachingAction.ASSESS_RETENTION}:
            raise NotImplementedError(
                "TRAIN answer keys cannot certify transfer or retention; use a separate probe evaluator"
            )
        if decision.target_concept_id != material.concept_id:
            raise ValueError("teacher decision and instructional material target different concepts")
        item = self.answers.get((material.concept_id, material.prompt))
        if item is None:
            raise ValueError("evaluation prompt is not in the authored lesson answer-key catalog")
        concept_id = material.concept_id
        correct = _normalize_answer(answer) == _normalize_answer(item["answer"])
        previous = learner.evidence_for(concept_id)
        attempt_number = self._attempts.get(concept_id, previous.attempts) + 1
        self._attempts[concept_id] = attempt_number
        assistance = (
            AssistanceLevel.NONE
            if decision.action is TeachingAction.INDEPENDENT_ATTEMPT
            else AssistanceLevel.HINT
            if decision.action is TeachingAction.GIVE_HINT
            else AssistanceLevel.EXPLANATION
        )
        guided = previous.guided_attempts + int(correct and assistance is not AssistanceLevel.NONE)
        independent = previous.independent_attempts + int(correct and assistance is AssistanceLevel.NONE)
        status = previous.status
        if correct and assistance is not AssistanceLevel.NONE:
            status = max(status, ConceptStatus.GUIDED)
        elif correct and independent >= 2:
            status = max(status, ConceptStatus.INDEPENDENT)
        elif correct:
            status = max(status, ConceptStatus.ATTEMPTED)
        else:
            status = max(status, ConceptStatus.ATTEMPTED)
        updated = ConceptEvidence(
            concept_id=concept_id,
            status=ConceptStatus(status),
            attempts=previous.attempts + 1,
            guided_attempts=guided,
            independent_attempts=independent,
            transfer_passes=previous.transfer_passes,
            retention_passes=previous.retention_passes,
            association_ids=previous.association_ids,
            observed_errors=previous.observed_errors if correct else previous.observed_errors + (ErrorKind.UNKNOWN,),
        )
        profile_rows = [row for row in learner.concepts if row.concept_id != concept_id]
        profile_rows.append(updated)
        target = self.target_by_practice.get(item["id"])
        targets = (target,) if correct and target is not None else ()
        response = StudentResponse(
            concept_id, correct, assistance, attempt_number,
            ErrorKind.UNKNOWN,
        )
        return EvaluationResult(response, LearnerProfile(tuple(profile_rows)), targets)


class CurriculumProgressionVerifier:
    """Fail closed unless an independent sealed-probe assessor verifies this checkpoint."""

    def __init__(self, assessor: Protocol | None = None) -> None:
        self.assessor = assessor
        self.last_evidence: dict | None = None

    def independently_qualifies(self, context: TeacherContext, checkpoint_sha256: str) -> bool:
        if self.assessor is None or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256):
            return False
        objective = context.curriculum.objective_for(context.curriculum.active_concept_id)
        if context.curriculum.deepest_missing_prerequisite(context.learner) is not None:
            return False
        result = self.assessor.assess(context, checkpoint_sha256)
        if not isinstance(result, dict):
            raise TypeError("independent assessor must return a structured evidence report")
        self.last_evidence = result
        if (result.get("checkpoint_sha256") != checkpoint_sha256
            or result.get("concept_id") != objective.concept_id
            or result.get("transfer_passed") is not True
            or result.get("retention_passed") is not True):
            return False
        return context.learner.status(objective.concept_id) >= objective.mastery_status



def build_native_lesson_runner(
    records: list[dict],
    tokenizer: ByteBPE,
    output: str | Path,
    options: LanguageOptions,
    ledger: str | Path,
    identities_by_concept: dict[str, tuple[str, ...]],
    stage_by_concept: dict[str, str],
    *,
    max_new_tokens: int = 48,
    seed: int = 42,
    progression: ProgressionVerifier | None = None,
    trainer: MicroTrainer | None = None,
) -> LessonRunner:
    """Compose the real V2 student, authored evaluator, teacher and safe trainer.

    The caller supplies the curriculum context to LessonRunner.run. A caller may
    inject a progression verifier configured with the sealed native probe
    assessor from ``probes.py`` and an already-constructed native trainer sharing
    the same output lineage; without a verifier, progression fails closed. This
    factory does not start training, accept a candidate, or itself certify
    transfer/retention.
    """
    selected_ids = [
        identity
        for identities in identities_by_concept.values()
        for identity in identities
    ]
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("native lesson requires unique explicit TRAIN source IDs")
    if set(stage_by_concept) != set(identities_by_concept):
        raise ValueError("each curriculum concept must have an explicit stage")
    if any(stage not in options.stages for stage in stage_by_concept.values()):
        raise ValueError("lesson source stage is outside the preregistered V2 training stages")
    if options.training_ids and set(options.training_ids) != set(selected_ids):
        raise ValueError("lesson source IDs must match the preregistered V2 training scope")
    lesson_options = replace(options, training_ids=tuple(sorted(selected_ids)))
    corpus = AcademyCorpus(records)
    catalog = build_verified_target_catalog(corpus, identities_by_concept, stage_by_concept)
    lesson_trainer = trainer or NativeTeacherMicroTrainer(
        records, tokenizer, output, lesson_options, ledger, catalog,
    )
    resolver = NativeCheckpointResolver(ledger, lesson_trainer)
    student = NativeV2Student(resolver, max_new_tokens=max_new_tokens, seed=seed)
    provider = AuthoredPracticeProvider(corpus, identities_by_concept, stage_by_concept)
    evaluator = CurriculumAnswerKeyEvaluator(
        corpus, identities_by_concept, stage_by_concept, catalog,
    )
    return LessonRunner(
        TeacherDecisionEngine(), provider, student, evaluator,
        progression or CurriculumProgressionVerifier(), lesson_trainer,
    )
