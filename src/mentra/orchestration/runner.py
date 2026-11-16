"""Auditable orchestration for adaptive, evidence-bounded lesson sessions.

This module coordinates explicit ports. It does not own model weights, evaluate
answers, generate lessons, persist state, or perform I/O at import time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Protocol

from ..teachers import (
    LearnerProfile,
    StudentResponse,
    TeacherContext,
    TeacherDecisionEngine,
    TeachingAction,
    TeachingDecision,
    VerifiedTeachingTarget,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class InstructionalMaterial:
    """One bounded teaching or assessment prompt selected for a teacher decision."""

    concept_id: str
    prompt: str
    content: str

    def __post_init__(self) -> None:
        if not self.concept_id.strip() or not self.prompt.strip():
            raise ValueError("instructional material requires a concept and prompt")


@dataclass(frozen=True)
class EvaluationResult:
    """Independent evaluation output; deliberately contains no raw student answer."""

    response: StudentResponse
    learner: LearnerProfile
    verified_targets: tuple[VerifiedTeachingTarget, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.response, StudentResponse) or not isinstance(self.learner, LearnerProfile):
            raise ValueError("evaluation must return typed response and learner evidence")
        if any(not isinstance(item, VerifiedTeachingTarget) for item in self.verified_targets):
            raise ValueError("evaluation targets must be independently verified records")
        if any(item.concept_id != self.response.concept_id for item in self.verified_targets):
            raise ValueError("verified teaching targets must match the evaluated concept")
        ids = [item.target_id for item in self.verified_targets]
        if len(set(ids)) != len(ids):
            raise ValueError("evaluation returned duplicate verified target IDs")


@dataclass(frozen=True)
class MicroUpdateResult:
    """Evidence returned by the training boundary after a verified micro-update."""

    student_id: str
    applied_target_ids: tuple[str, ...]
    parent_checkpoint_sha256: str
    child_checkpoint_sha256: str
    parent_weights_sha256: str
    child_weights_sha256: str
    optimizer_steps: int

    def __post_init__(self) -> None:
        if not self.student_id.strip() or not self.applied_target_ids:
            raise ValueError("micro-update result requires a student and applied targets")
        hashes = (
            self.parent_checkpoint_sha256, self.child_checkpoint_sha256,
            self.parent_weights_sha256, self.child_weights_sha256,
        )
        if any(not _SHA256.fullmatch(value) for value in hashes):
            raise ValueError("micro-update result requires four valid SHA-256 fingerprints")
        if self.parent_checkpoint_sha256 == self.child_checkpoint_sha256:
            raise ValueError("micro-update must produce a distinct candidate checkpoint")
        if self.parent_weights_sha256 == self.child_weights_sha256:
            raise ValueError("micro-update must demonstrate an actual weight change")
        if (not isinstance(self.optimizer_steps, int) or isinstance(self.optimizer_steps, bool)
            or self.optimizer_steps < 1):
            raise ValueError("micro-update must report at least one optimizer step")
        if len(set(self.applied_target_ids)) != len(self.applied_target_ids):
            raise ValueError("applied target IDs must be unique")


class InstructionProvider(Protocol):
    def provide(self, decision: TeachingDecision) -> InstructionalMaterial: ...


class StudentPort(Protocol):
    def attempt(self, student_id: str, checkpoint_sha256: str, material: InstructionalMaterial) -> str: ...


class IndependentEvaluator(Protocol):
    def evaluate(
        self, decision: TeachingDecision, material: InstructionalMaterial, answer: str,
        learner: LearnerProfile,
    ) -> EvaluationResult: ...


class MicroTrainer(Protocol):
    def apply_update(
        self, student_id: str, parent_checkpoint_sha256: str, parent_weights_sha256: str,
        targets: tuple[VerifiedTeachingTarget, ...],
    ) -> MicroUpdateResult: ...


class ProgressionVerifier(Protocol):
    def independently_qualifies(
        self, context: TeacherContext, checkpoint_sha256: str,
    ) -> bool: ...


@dataclass(frozen=True)
class TraceEvent:
    sequence: int
    kind: str
    objective_id: str
    concept_id: str
    summary: str


@dataclass(frozen=True)
class SessionResult:
    student_id: str
    status: str
    context: TeacherContext
    trace: tuple[TraceEvent, ...]
    turns: int
    checkpoint_sha256: str
    weights_sha256: str


class LessonRunner:
    """Run a bounded teacher/student/evaluator loop without weakening curriculum authority."""

    def __init__(
        self,
        teacher: TeacherDecisionEngine,
        instruction_provider: InstructionProvider,
        student: StudentPort,
        evaluator: IndependentEvaluator,
        progression: ProgressionVerifier,
        trainer: MicroTrainer | None = None,
    ) -> None:
        self._teacher = teacher
        self._instruction_provider = instruction_provider
        self._student = student
        self._evaluator = evaluator
        self._progression = progression
        self._trainer = trainer

    def run(
        self, student_id: str, context: TeacherContext, *,
        initial_checkpoint_sha256: str, initial_weights_sha256: str, max_turns: int = 32,
    ) -> SessionResult:
        if not student_id.strip():
            raise ValueError("a stable student ID is required")
        if not isinstance(context, TeacherContext):
            raise TypeError("lesson runner requires a typed TeacherContext")
        if not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        if not _SHA256.fullmatch(initial_checkpoint_sha256) or not _SHA256.fullmatch(initial_weights_sha256):
            raise ValueError("session must start from a verified checkpoint and weight fingerprint")

        current_checkpoint = initial_checkpoint_sha256
        current_weights = initial_weights_sha256
        trace: list[TraceEvent] = []
        for turn in range(1, max_turns + 1):
            decision = self._teacher.decide(context)
            trace.append(self._event(
                trace, "teacher_decision", context, decision.target_concept_id,
                f"{decision.action.value}: {decision.instructional_brief}",
            ))

            if decision.action is TeachingAction.ADVANCE:
                if not self._progression.independently_qualifies(context, current_checkpoint):
                    trace.append(self._event(
                        trace, "progression_blocked", context, decision.target_concept_id,
                        "Teacher recommended advancement, but independent progression criteria did not pass.",
                    ))
                    return SessionResult(
                        student_id, "progression_blocked", context, tuple(trace), turn,
                        current_checkpoint, current_weights,
                    )
                trace.append(self._event(
                    trace, "progression_verified", context, decision.target_concept_id,
                    "Independent progression verifier confirmed curriculum-owned mastery criteria.",
                ))
                return SessionResult(
                    student_id, "advance_verified", context, tuple(trace), turn,
                    current_checkpoint, current_weights,
                )

            if decision.action is TeachingAction.REQUEST_WEIGHT_UPDATE:
                if self._trainer is None:
                    raise RuntimeError("teacher requested a micro-update but no safe training port is configured")
                selected = {item.target_id: item for item in context.pending_verified_targets}
                if not set(decision.update_target_ids).issubset(selected):
                    raise ValueError("teacher update request references unavailable verified targets")
                targets = tuple(selected[target_id] for target_id in decision.update_target_ids)
                if len({item.concept_id for item in targets}) != 1:
                    raise ValueError("micro-update cannot mix concept targets")
                update = self._trainer.apply_update(student_id, current_checkpoint, current_weights, targets)
                required_update_fields = (
                    "student_id", "applied_target_ids", "parent_checkpoint_sha256",
                    "child_checkpoint_sha256", "parent_weights_sha256",
                    "child_weights_sha256", "optimizer_steps",
                )
                if any(not hasattr(update, field) for field in required_update_fields):
                    raise TypeError("training port must return complete micro-update evidence")
                if (not isinstance(update.optimizer_steps, int) or isinstance(update.optimizer_steps, bool)
                    or update.optimizer_steps < 1):
                    raise ValueError("training port must report positive optimizer-step evidence")
                if update.student_id != student_id:
                    raise ValueError("training port changed the student identity")
                if update.parent_checkpoint_sha256 != current_checkpoint:
                    raise ValueError("micro-update parent checkpoint breaks the active student lineage")
                if update.parent_weights_sha256 != current_weights:
                    raise ValueError("micro-update parent weights break the active student lineage")
                hashes = (
                    update.parent_checkpoint_sha256, update.child_checkpoint_sha256,
                    update.parent_weights_sha256, update.child_weights_sha256,
                )
                if any(not isinstance(value, str) or not _SHA256.fullmatch(value) for value in hashes):
                    raise ValueError("training port returned invalid checkpoint or weight fingerprints")
                if (update.child_checkpoint_sha256 == current_checkpoint or
                    update.child_weights_sha256 == current_weights):
                    raise ValueError("micro-update must produce a distinct checkpoint and changed weights")
                if (not isinstance(update.applied_target_ids, (tuple, list)) or
                    any(not isinstance(item, str) or not item.strip() for item in update.applied_target_ids) or
                    len(set(update.applied_target_ids)) != len(update.applied_target_ids) or
                    set(update.applied_target_ids) != set(decision.update_target_ids)):
                    raise ValueError("training port applied a different or malformed target set")
                remaining = tuple(
                    item for item in context.pending_verified_targets
                    if item.target_id not in set(update.applied_target_ids)
                )
                context = replace(context, pending_verified_targets=remaining, latest_response=None)
                current_checkpoint = update.child_checkpoint_sha256
                current_weights = update.child_weights_sha256
                trace.append(self._event(
                    trace, "micro_update_applied", context, decision.target_concept_id,
                    f"Applied {len(update.applied_target_ids)} verified targets in {update.optimizer_steps} steps; "
                    f"checkpoint {update.parent_checkpoint_sha256} -> {update.child_checkpoint_sha256}; "
                    f"weights {update.parent_weights_sha256} -> {update.child_weights_sha256}.",
                ))
                continue

            material = self._instruction_provider.provide(decision)
            if not isinstance(material, InstructionalMaterial):
                raise TypeError("instruction provider must return InstructionalMaterial")
            if material.concept_id != decision.target_concept_id:
                raise ValueError("instruction provider changed the teacher-selected concept")
            trace.append(self._event(
                trace, "instruction_presented", context, material.concept_id,
                f"Presented {decision.strategy.value} instruction and bounded task.",
            ))
            answer = self._student.attempt(student_id, current_checkpoint, material)
            if not isinstance(answer, str):
                raise TypeError("student port must return a text response")
            evaluated = self._evaluator.evaluate(decision, material, answer, context.learner)
            if not isinstance(evaluated, EvaluationResult):
                raise TypeError("independent evaluator must return EvaluationResult")
            if evaluated.response.concept_id != material.concept_id:
                raise ValueError("evaluator returned evidence for a different concept")
            pending_ids = {item.target_id for item in context.pending_verified_targets}
            new_ids = {item.target_id for item in evaluated.verified_targets}
            if pending_ids & new_ids:
                raise ValueError("verified target IDs must be unique across the pending micro-sequence")
            context = replace(
                context,
                learner=evaluated.learner,
                latest_response=evaluated.response,
                pending_verified_targets=context.pending_verified_targets + evaluated.verified_targets,
            )
            trace.append(self._event(
                trace, "independent_evaluation", context, material.concept_id,
                f"Attempt {evaluated.response.attempt_number}: "
                f"{'correct' if evaluated.response.correct else 'incorrect'}; "
                f"assistance={evaluated.response.assistance.value}; "
                f"verified_targets={len(evaluated.verified_targets)}.",
            ))

        return SessionResult(
            student_id, "turn_limit_reached", context, tuple(trace), max_turns,
            current_checkpoint, current_weights,
        )

    @staticmethod
    def _event(
        trace: list[TraceEvent], kind: str, context: TeacherContext, concept_id: str, summary: str,
    ) -> TraceEvent:
        return TraceEvent(
            sequence=len(trace) + 1,
            kind=kind,
            objective_id=context.curriculum.active_concept_id,
            concept_id=concept_id,
            summary=summary,
        )
