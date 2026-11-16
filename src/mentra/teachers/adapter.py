"""Adaptive instructional decision policy and safety validation."""
from __future__ import annotations

from .contracts import (
    AssistanceLevel,
    ConceptStatus,
    IllustrationMode,
    TeacherAdapter,
    TeacherContext,
    TeachingAction,
    TeachingDecision,
    TeachingStrategy,
)


class RuleBasedTeacher:
    """Deterministic local teaching policy; no network or external model is invoked."""

    def propose(self, context: TeacherContext) -> TeachingDecision:
        curriculum = context.curriculum
        learner = context.learner
        active_id = curriculum.active_concept_id
        missing = curriculum.deepest_missing_prerequisite(learner)
        if missing:
            status = learner.status(missing)
            strategy = (
                TeachingStrategy.WORKED_EXAMPLE
                if status is ConceptStatus.UNKNOWN
                else TeachingStrategy.ALTERNATIVE_EXPLANATION
            )
            return self._make(
                context, TeachingAction.TEACH_PREREQUISITE, missing, strategy,
                "Teach the deepest unmet prerequisite before returning to the active objective.",
                f"The curriculum requires prerequisite {missing} before {active_id}; "
                "its required evidence is not present.",
            )

        response = context.latest_response
        if response and not response.correct:
            if response.missing_prerequisite_id:
                missing_status = curriculum.required_status_for(
                    response.missing_prerequisite_id, response.concept_id
                )
                if missing_status and learner.status(response.missing_prerequisite_id) < missing_status:
                    return self._make(
                        context, TeachingAction.TEACH_PREREQUISITE, response.missing_prerequisite_id,
                        TeachingStrategy.WORKED_EXAMPLE,
                        "Teach the identified missing prerequisite, then reassess it independently.",
                        "The evaluated error identifies a prerequisite gap that the learner has not yet cleared.",
                    )
            if learner.status(response.concept_id) is ConceptStatus.UNKNOWN:
                return self._make(
                    context, TeachingAction.INTRODUCE_CONCEPT, response.concept_id,
                    TeachingStrategy.WORKED_EXAMPLE,
                    "Introduce the concept with its explanation and one different worked example.",
                    "The first independent attempt exposed an unfamiliar concept; begin with a verified worked example.",
                )
            if response.attempt_number == 1:
                return self._make(
                    context, TeachingAction.GIVE_HINT, response.concept_id, TeachingStrategy.HINT,
                    "Give one small hint without revealing the answer; connect it to demonstrated knowledge.",
                    f"The first attempt was incorrect ({response.error_kind.value}); "
                    "provide limited support before changing strategy.",
                )
            return self._make(
                context, TeachingAction.CHANGE_EXPLANATION, response.concept_id, TeachingStrategy.ALTERNATIVE_EXPLANATION,
                "Change the explanation and example; do not repeat the same wording or expose an exam answer.",
                f"The student remains incorrect after {response.attempt_number} attempts; "
                "switch the teaching approach.",
            )

        if response and response.correct and response.assistance is not AssistanceLevel.NONE:
            return self._make(
                context, TeachingAction.INDEPENDENT_ATTEMPT, response.concept_id, TeachingStrategy.INDEPENDENT_PRACTICE,
                "Fade the assistance and ask for a fresh attempt without hints or a displayed answer.",
                "The latest correct response required assistance, so independent capability is not yet established.",
            )
        if response and response.correct and response.assistance is AssistanceLevel.NONE:
            if learner.status(response.concept_id) < ConceptStatus.INDEPENDENT:
                return self._make(
                    context, TeachingAction.INDEPENDENT_ATTEMPT, response.concept_id,
                    TeachingStrategy.INDEPENDENT_PRACTICE,
                    "Ask for another fresh unassisted example before treating the concept as independent.",
                    "One correct unassisted response is evidence, but not enough repeated evidence for independence.",
                )

        if len(context.pending_verified_targets) >= context.min_targets_per_update:
            target_ids = tuple(item.target_id for item in context.pending_verified_targets)
            update_concept_id = context.pending_verified_targets[0].concept_id
            return self._make(
                context, TeachingAction.REQUEST_WEIGHT_UPDATE, update_concept_id, TeachingStrategy.NONE,
                "Request a micro-update using only these curriculum-verified target records.",
                "The verified teaching sequence reached the configured threshold of "
                f"{context.min_targets_per_update} targets after the latest response was addressed.",
                update_target_ids=target_ids,
            )

        status = learner.status(active_id)
        if status is ConceptStatus.UNKNOWN:
            return self._make(
                context, TeachingAction.INTRODUCE_CONCEPT, active_id, TeachingStrategy.WORKED_EXAMPLE,
                "Introduce the objective with a small worked example at the learner's demonstrated level.",
                "No evidence shows that this concept has been introduced yet.",
            )
        if status < ConceptStatus.GUIDED:
            return self._make(
                context, TeachingAction.GUIDED_PRACTICE, active_id, TeachingStrategy.SCAFFOLDED_PRACTICE,
                "Use a partially completed example and gradually remove the scaffold.",
                "The learner has been introduced to the concept but has not demonstrated guided practice yet.",
            )
        if status < ConceptStatus.INDEPENDENT:
            return self._make(
                context, TeachingAction.INDEPENDENT_ATTEMPT, active_id, TeachingStrategy.INDEPENDENT_PRACTICE,
                "Ask for a fresh attempt without hints, worked answers or answer-containing prompts.",
                "Guided success is not evidence of independent performance.",
            )
        if status < ConceptStatus.TRANSFER_VERIFIED:
            return self._make(
                context, TeachingAction.ASSESS_TRANSFER, active_id, TeachingStrategy.TRANSFER_PROBE,
                "Assess the concept with unfamiliar examples and no instructional assistance.",
                "Independent performance is present, but transfer to unfamiliar examples is not verified.",
            )
        if status < ConceptStatus.RETENTION_VERIFIED:
            return self._make(
                context, TeachingAction.ASSESS_RETENTION, active_id, TeachingStrategy.RETENTION_PROBE,
                "Run a separate no-hint retention probe using the curriculum's approved assessment source.",
                "Transfer is verified, but retention evidence is still missing.",
            )
        return self._make(
            context, TeachingAction.ADVANCE, active_id, TeachingStrategy.NONE,
            "Recommend the next curriculum objective; the progression controller remains responsible for acceptance.",
            "The learner has met the active objective's curriculum-defined mastery status "
            "and prerequisite requirements.",
        )

    @staticmethod
    def _make(
        context: TeacherContext,
        action: TeachingAction,
        target_id: str,
        strategy: TeachingStrategy,
        brief: str,
        rationale: str,
        update_target_ids: tuple[str, ...] = (),
    ) -> TeachingDecision:
        association_strategies = (
            TeachingStrategy.WORKED_EXAMPLE,
            TeachingStrategy.HINT,
            TeachingStrategy.ALTERNATIVE_EXPLANATION,
            TeachingStrategy.FAMILIAR_ASSOCIATION,
        )
        associations = (
            context.learner.demonstrated_associations(target_id)
            if strategy in association_strategies
            else ()
        )
        if strategy in association_strategies and associations:
            illustration = IllustrationMode.FAMILIAR_ASSOCIATION
        elif strategy in association_strategies:
            illustration = IllustrationMode.SYMBOLIC
        else:
            illustration = IllustrationMode.NONE
        return TeachingDecision(
            objective_id=context.curriculum.active_concept_id,
            action=action,
            target_concept_id=target_id,
            strategy=strategy,
            illustration_mode=illustration,
            association_ids=associations,
            instructional_brief=brief,
            rationale=rationale,
            update_target_ids=update_target_ids,
        )


class AssociationFirstTeacher(RuleBasedTeacher):
    """Reference strategy that reuses demonstrated knowledge before repeating instructions.

    It makes the same curriculum teachable by a different valid method: when a
    learner has independently demonstrated an association, an incorrect attempt
    receives a different explanation built on that association instead of a
    generic hint. All decisions still pass the shared validator.
    """

    def propose(self, context: TeacherContext) -> TeachingDecision:
        response = context.latest_response
        if (
            response is not None
            and not response.correct
            and context.curriculum.deepest_missing_prerequisite(context.learner) is None
            and context.learner.demonstrated_associations(response.concept_id)
        ):
            return self._make(
                context, TeachingAction.CHANGE_EXPLANATION, response.concept_id,
                TeachingStrategy.FAMILIAR_ASSOCIATION,
                "Re-explain using an association the learner already demonstrated independently.",
                "A first explanation failed; reuse proven knowledge rather than repeat a hint.",
            )
        return super().propose(context)


class TeacherDecisionEngine:
    """Validates teacher proposals against curriculum, evidence and training safety rules."""

    def __init__(self, adapter: TeacherAdapter | None = None) -> None:
        self._adapter = adapter or RuleBasedTeacher()

    def decide(self, context: TeacherContext) -> TeachingDecision:
        decision = self._adapter.propose(context)
        self._validate(context, decision)
        return decision

    @staticmethod
    def _validate(context: TeacherContext, decision: TeachingDecision) -> None:
        if not isinstance(decision, TeachingDecision):
            raise TypeError("teacher adapter must return a TeachingDecision")
        curriculum = context.curriculum
        active_id = curriculum.active_concept_id
        allowed = curriculum.ancestors(active_id) | {active_id}
        if decision.objective_id != active_id:
            raise ValueError("teacher cannot replace the active curriculum objective")
        if decision.target_concept_id not in allowed:
            raise ValueError("teacher target is outside the active objective and its prerequisites")
        demonstrated = set(context.learner.demonstrated_associations(decision.target_concept_id))
        if not set(decision.association_ids).issubset(demonstrated):
            raise ValueError("teacher may only use associations backed by demonstrated learner knowledge")
        if decision.action is TeachingAction.TEACH_PREREQUISITE:
            descendant_id = active_id
            response = context.latest_response
            if response and response.missing_prerequisite_id == decision.target_concept_id:
                descendant_id = response.concept_id
            required = curriculum.required_status_for(decision.target_concept_id, descendant_id)
            deepest_missing = curriculum.deepest_missing_prerequisite(context.learner)
            if required is None or context.learner.status(decision.target_concept_id) >= required:
                raise ValueError("teacher cannot assign a prerequisite already satisfied by the learner")
            if decision.target_concept_id != deepest_missing:
                raise ValueError("teacher must decompose to the deepest unmet prerequisite")
        elif decision.action is not TeachingAction.REQUEST_WEIGHT_UPDATE and decision.target_concept_id != active_id:
            response = context.latest_response
            response_guidance = {
                TeachingAction.INTRODUCE_CONCEPT,
                TeachingAction.GIVE_HINT,
                TeachingAction.CHANGE_EXPLANATION,
                TeachingAction.INDEPENDENT_ATTEMPT,
            }
            if (
                not response
                or decision.action not in response_guidance
                or decision.target_concept_id != response.concept_id
            ):
                raise ValueError("teaching actions must target the active objective or latest response concept")
        if decision.illustration_mode is IllustrationMode.FAMILIAR_ASSOCIATION and not decision.association_ids:
            raise ValueError("familiar-association illustrations require demonstrated associations")
        if decision.association_ids and decision.illustration_mode is not IllustrationMode.FAMILIAR_ASSOCIATION:
            raise ValueError("association IDs require familiar-association illustration mode")
        if decision.action is TeachingAction.ASSESS_TRANSFER:
            if context.learner.status(decision.target_concept_id) < ConceptStatus.INDEPENDENT:
                raise ValueError("transfer assessment requires independent evidence first")
        if decision.action is TeachingAction.ASSESS_RETENTION:
            if context.learner.status(decision.target_concept_id) < ConceptStatus.TRANSFER_VERIFIED:
                raise ValueError("retention assessment requires transfer evidence first")
        if decision.action is TeachingAction.ADVANCE:
            active = curriculum.objective_for(active_id)
            if decision.target_concept_id != active_id:
                raise ValueError("advance decisions must target the active curriculum objective")
            if context.learner.status(active_id) < active.mastery_status:
                raise ValueError("teacher cannot advance before curriculum-defined mastery evidence")
            if curriculum.deepest_missing_prerequisite(context.learner):
                raise ValueError("teacher cannot advance while a prerequisite is below its required status")
        if decision.action is TeachingAction.REQUEST_WEIGHT_UPDATE:
            available = {item.target_id for item in context.pending_verified_targets}
            if len(decision.update_target_ids) < context.min_targets_per_update:
                raise ValueError("weight updates require the configured number of verified micro-sequence targets")
            if not set(decision.update_target_ids).issubset(available):
                raise ValueError("weight updates may use only pending verified target records")
            selected = [
                item for item in context.pending_verified_targets if item.target_id in decision.update_target_ids
            ]
            if {item.concept_id for item in selected} != {decision.target_concept_id}:
                raise ValueError("one micro-update may target only its selected concept")
        elif decision.update_target_ids:
            raise ValueError("only a weight-update decision may include training target IDs")
