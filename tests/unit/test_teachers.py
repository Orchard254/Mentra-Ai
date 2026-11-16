import pytest

from mentra.teachers import (
    AssistanceLevel,
    AssociationFirstTeacher,
    ConceptEvidence,
    ConceptObjective,
    ConceptStatus,
    CurriculumContext,
    ErrorKind,
    IllustrationMode,
    LearnerProfile,
    StudentResponse,
    TeacherContext,
    TeacherDecisionEngine,
    TeachingAction,
    TeachingDecision,
    TeachingStrategy,
    VerifiedTeachingTarget,
    VerifierKind,
)


def curriculum():
    return CurriculumContext(
        objectives=(
            ConceptObjective("letters", "Recognize the symbols"),
            ConceptObjective("syllables", "Combine known letters", prerequisites=("letters",)),
            ConceptObjective("words", "Combine known syllables", prerequisites=("syllables",)),
        ),
        active_concept_id="words",
    )


def evidence(concept_id, status, **kwargs):
    counts = {
        "attempts": int(status >= ConceptStatus.ATTEMPTED),
        "guided_attempts": int(status is ConceptStatus.GUIDED),
        "independent_attempts": int(status >= ConceptStatus.INDEPENDENT),
        "transfer_passes": int(status >= ConceptStatus.TRANSFER_VERIFIED),
        "retention_passes": int(status >= ConceptStatus.RETENTION_VERIFIED),
    }
    counts.update(kwargs)
    return ConceptEvidence(concept_id, status=status, **counts)


def profile_for_words(status=ConceptStatus.UNKNOWN):
    return LearnerProfile(
        concepts=(
            evidence("letters", ConceptStatus.TRANSFER_VERIFIED),
            evidence("syllables", ConceptStatus.TRANSFER_VERIFIED),
            evidence("words", status),
        )
    )


def test_curriculum_rejects_cycles_and_unknown_prerequisites():
    with pytest.raises(ValueError, match="unknown prerequisite"):
        CurriculumContext((ConceptObjective("a", "A", prerequisites=("missing",)),), "a")
    with pytest.raises(ValueError, match="cycle"):
        CurriculumContext((ConceptObjective("a", "A", prerequisites=("b",)),
                           ConceptObjective("b", "B", prerequisites=("a",))), "a")


def test_teacher_decomposes_to_deepest_unmet_prerequisite():
    graph = curriculum()
    profile = LearnerProfile(concepts=(evidence("letters", ConceptStatus.UNKNOWN),))
    decision = TeacherDecisionEngine().decide(TeacherContext(graph, profile))
    assert decision.action is TeachingAction.TEACH_PREREQUISITE
    assert decision.target_concept_id == "letters"


def test_unknown_concept_starts_with_worked_example():
    decision = TeacherDecisionEngine().decide(TeacherContext(curriculum(), profile_for_words()))
    assert decision.action is TeachingAction.INTRODUCE_CONCEPT
    assert decision.strategy is TeachingStrategy.WORKED_EXAMPLE
    assert decision.illustration_mode is IllustrationMode.SYMBOLIC


def test_wrong_attempt_uses_only_demonstrated_associations():
    profile = LearnerProfile(concepts=(
        evidence("letters", ConceptStatus.TRANSFER_VERIFIED),
        evidence("syllables", ConceptStatus.TRANSFER_VERIFIED),
        evidence("words", ConceptStatus.ATTEMPTED, association_ids=("letters", "syllables")),
    ))
    response = StudentResponse("words", False, AssistanceLevel.NONE, 1, ErrorKind.CONCEPT_CONFUSION)
    decision = TeacherDecisionEngine().decide(TeacherContext(curriculum(), profile, response))
    assert decision.action is TeachingAction.GIVE_HINT
    assert decision.illustration_mode is IllustrationMode.FAMILIAR_ASSOCIATION
    assert decision.association_ids == ("letters", "syllables")


def test_repeated_wrong_attempt_changes_explanation():
    response = StudentResponse("words", False, AssistanceLevel.HINT, 2, ErrorKind.PROCEDURAL)
    decision = TeacherDecisionEngine().decide(
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.ATTEMPTED), response)
    )
    assert decision.action is TeachingAction.CHANGE_EXPLANATION
    assert decision.strategy is TeachingStrategy.ALTERNATIVE_EXPLANATION


def test_guided_success_fades_to_an_independent_attempt():
    response = StudentResponse("words", True, AssistanceLevel.EXPLANATION, 1)
    decision = TeacherDecisionEngine().decide(
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.GUIDED), response)
    )
    assert decision.action is TeachingAction.INDEPENDENT_ATTEMPT


def test_independent_success_requires_transfer_then_retention():
    engine = TeacherDecisionEngine()
    graph = curriculum()
    transfer = engine.decide(TeacherContext(graph, profile_for_words(ConceptStatus.INDEPENDENT)))
    assert transfer.action is TeachingAction.ASSESS_TRANSFER
    retained = engine.decide(TeacherContext(graph, profile_for_words(ConceptStatus.TRANSFER_VERIFIED)))
    assert retained.action is TeachingAction.ASSESS_RETENTION
    advance = engine.decide(TeacherContext(graph, profile_for_words(ConceptStatus.RETENTION_VERIFIED)))
    assert advance.action is TeachingAction.ADVANCE


def test_micro_update_requires_a_batch_of_verified_targets():
    graph = curriculum()
    profile = profile_for_words(ConceptStatus.GUIDED)
    targets = tuple(
        VerifiedTeachingTarget(f"target-{i}", "words", f"train/words/{i}", VerifierKind.DETERMINISTIC)
        for i in range(3)
    )
    decision = TeacherDecisionEngine().decide(TeacherContext(graph, profile, pending_verified_targets=targets))
    assert decision.action is TeachingAction.REQUEST_WEIGHT_UPDATE
    assert decision.update_target_ids == ("target-0", "target-1", "target-2")


def test_unverified_student_response_cannot_be_used_as_a_training_target():
    graph = curriculum()
    response = StudentResponse("words", False, AssistanceLevel.NONE, 1, ErrorKind.UNKNOWN)
    decision = TeacherDecisionEngine().decide(TeacherContext(graph, profile_for_words(), response))
    assert decision.action is TeachingAction.INTRODUCE_CONCEPT
    assert decision.update_target_ids == ()


def test_teacher_cannot_advance_before_mastery_or_weaken_curriculum():
    graph = curriculum()
    profile = profile_for_words(ConceptStatus.INDEPENDENT)

    class PrematureTeacher:
        def propose(self, context):
            return TeachingDecision(
                objective_id="words", action=TeachingAction.ADVANCE, target_concept_id="words",
                strategy=TeachingStrategy.NONE, illustration_mode=IllustrationMode.NONE,
                association_ids=(), instructional_brief="Advance now.", rationale="I want to move on.",
            )

    with pytest.raises(ValueError, match="mastery"):
        TeacherDecisionEngine(PrematureTeacher()).decide(TeacherContext(graph, profile))


def test_teacher_cannot_use_unknown_association_or_unverified_update_ids():
    graph = curriculum()
    profile = profile_for_words(ConceptStatus.GUIDED)

    class UnsafeAssociationTeacher:
        def propose(self, context):
            return TeachingDecision(
                objective_id="words", action=TeachingAction.GIVE_HINT, target_concept_id="words",
                strategy=TeachingStrategy.HINT, illustration_mode=IllustrationMode.FAMILIAR_ASSOCIATION,
                association_ids=("unknown-concept",), instructional_brief="Use an association.",
                rationale="Association is not demonstrated.",
            )

    with pytest.raises(ValueError, match="demonstrated"):
        TeacherDecisionEngine(UnsafeAssociationTeacher()).decide(TeacherContext(graph, profile))

    targets = tuple(
        VerifiedTeachingTarget(f"target-{i}", "words", f"train/{i}", VerifierKind.INDEPENDENT_REVIEW)
        for i in range(3)
    )

    class UnsafeUpdateTeacher:
        def propose(self, context):
            return TeachingDecision(
                objective_id="words", action=TeachingAction.REQUEST_WEIGHT_UPDATE, target_concept_id="words",
                strategy=TeachingStrategy.NONE, illustration_mode=IllustrationMode.NONE,
                association_ids=(), instructional_brief="Update.", rationale="Bad target reference.",
                update_target_ids=("not-verified", "target-1", "target-2"),
            )

    with pytest.raises(ValueError, match="pending verified"):
        TeacherDecisionEngine(UnsafeUpdateTeacher()).decide(
            TeacherContext(graph, profile, pending_verified_targets=targets)
        )


def test_teacher_cannot_skip_a_deeper_missing_prerequisite():
    graph = curriculum()
    profile = LearnerProfile(concepts=(evidence("letters", ConceptStatus.UNKNOWN),))

    class SkippingTeacher:
        def propose(self, context):
            return TeachingDecision(
                objective_id="words", action=TeachingAction.TEACH_PREREQUISITE,
                target_concept_id="syllables", strategy=TeachingStrategy.WORKED_EXAMPLE,
                illustration_mode=IllustrationMode.SYMBOLIC, association_ids=(),
                instructional_brief="Teach syllables first.", rationale="Skip the deeper gap.",
            )

    with pytest.raises(ValueError, match="deepest unmet prerequisite"):
        TeacherDecisionEngine(SkippingTeacher()).decide(TeacherContext(graph, profile))


def test_micro_update_cannot_mix_a_different_concept_into_the_target_batch():
    graph = curriculum()
    profile = profile_for_words(ConceptStatus.GUIDED)
    targets = tuple(
        VerifiedTeachingTarget(f"target-{i}", "letters", f"train/letters/{i}", VerifierKind.DETERMINISTIC)
        for i in range(3)
    )

    class WrongConceptTeacher:
        def propose(self, context):
            return TeachingDecision(
                objective_id="words", action=TeachingAction.REQUEST_WEIGHT_UPDATE,
                target_concept_id="words", strategy=TeachingStrategy.NONE,
                illustration_mode=IllustrationMode.NONE, association_ids=(),
                instructional_brief="Update words.", rationale="Targets actually belong to letters.",
                update_target_ids=tuple(item.target_id for item in context.pending_verified_targets),
            )

    with pytest.raises(ValueError, match="selected concept"):
        TeacherDecisionEngine(WrongConceptTeacher()).decide(
            TeacherContext(graph, profile, pending_verified_targets=targets)
        )


def test_teacher_targets_the_concept_of_a_prerequisite_response():
    response = StudentResponse("syllables", False, AssistanceLevel.NONE, 1, ErrorKind.PROCEDURAL)
    decision = TeacherDecisionEngine().decide(
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.UNKNOWN), response)
    )
    # The attempted concept is a known prerequisite of the active objective; a
    # first procedural error gets limited support while still targeting that
    # prerequisite concept rather than silently switching to "words".
    assert decision.action is TeachingAction.GIVE_HINT
    assert decision.target_concept_id == "syllables"


def test_same_curriculum_supports_two_valid_instructional_strategies():
    profile = LearnerProfile(concepts=(
        evidence("letters", ConceptStatus.TRANSFER_VERIFIED),
        evidence("syllables", ConceptStatus.TRANSFER_VERIFIED),
        evidence("words", ConceptStatus.ATTEMPTED, association_ids=("letters",)),
    ))
    response = StudentResponse("words", False, AssistanceLevel.NONE, 1, ErrorKind.PROCEDURAL)
    context = TeacherContext(curriculum(), profile, response)
    reference = TeacherDecisionEngine().decide(context)
    association_first = TeacherDecisionEngine(AssociationFirstTeacher()).decide(context)
    assert reference.action is TeachingAction.GIVE_HINT
    assert association_first.action is TeachingAction.CHANGE_EXPLANATION
    assert association_first.strategy is TeachingStrategy.FAMILIAR_ASSOCIATION
    assert association_first.association_ids == ("letters",)
    assert (reference.objective_id, association_first.objective_id) == ("words", "words")


def test_pending_micro_sequence_cannot_mix_concepts():
    targets = (
        VerifiedTeachingTarget("one", "words", "train/words/one", VerifierKind.DETERMINISTIC),
        VerifiedTeachingTarget("two", "letters", "train/letters/two", VerifierKind.DETERMINISTIC),
    )
    with pytest.raises(ValueError, match="one concept"):
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.GUIDED), pending_verified_targets=targets)


def test_weight_update_decision_does_not_carry_unrelated_association_payload():
    graph = curriculum()
    profile = LearnerProfile(concepts=(
        evidence("letters", ConceptStatus.TRANSFER_VERIFIED),
        evidence("syllables", ConceptStatus.TRANSFER_VERIFIED),
        evidence("words", ConceptStatus.GUIDED, association_ids=("letters", "syllables")),
    ))
    targets = tuple(
        VerifiedTeachingTarget(f"target-{i}", "words", f"train/words/{i}", VerifierKind.DETERMINISTIC)
        for i in range(3)
    )
    decision = TeacherDecisionEngine().decide(TeacherContext(graph, profile, pending_verified_targets=targets))
    assert decision.action is TeachingAction.REQUEST_WEIGHT_UPDATE
    assert decision.association_ids == ()
    assert decision.illustration_mode is IllustrationMode.NONE


def test_teacher_contract_rejects_untyped_or_invalid_control_values():
    with pytest.raises(ValueError, match="verifier kind"):
        VerifiedTeachingTarget("target", "words", "train/words/target", "not-a-verifier")
    with pytest.raises(ValueError, match="positive integer"):
        TeacherContext(curriculum(), profile_for_words(), min_targets_per_update=1.5)
    with pytest.raises(ValueError, match="typed assistance"):
        StudentResponse("words", False, "none", 1)


def test_response_cannot_claim_an_unrelated_missing_prerequisite():
    response = StudentResponse(
        "syllables", False, AssistanceLevel.NONE, 1, ErrorKind.MISSING_PREREQUISITE,
        missing_prerequisite_id="words",
    )
    with pytest.raises(ValueError, match="not a prerequisite of the response concept"):
        TeacherContext(curriculum(), profile_for_words(), response)


def test_learner_profile_cannot_claim_attempted_or_guided_without_evidence():
    with pytest.raises(ValueError, match="attempt evidence"):
        ConceptEvidence("concept", status=ConceptStatus.ATTEMPTED)
    with pytest.raises(ValueError, match="guided-attempt evidence"):
        ConceptEvidence("concept", status=ConceptStatus.GUIDED, attempts=1)


def test_first_wrong_attempt_introduces_unknown_concept_before_hint():
    response = StudentResponse("words", False, AssistanceLevel.NONE, 1, ErrorKind.UNKNOWN)
    decision = TeacherDecisionEngine().decide(
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.UNKNOWN), response)
    )
    assert decision.action is TeachingAction.INTRODUCE_CONCEPT
    assert decision.strategy is TeachingStrategy.WORKED_EXAMPLE


def test_one_unassisted_success_requests_a_fresh_independent_attempt():
    response = StudentResponse("words", True, AssistanceLevel.NONE, 1)
    decision = TeacherDecisionEngine().decide(
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.ATTEMPTED), response)
    )
    assert decision.action is TeachingAction.INDEPENDENT_ATTEMPT


def test_teacher_addresses_an_error_before_requesting_a_micro_update():
    response = StudentResponse("words", False, AssistanceLevel.NONE, 1, ErrorKind.PROCEDURAL)
    targets = tuple(
        VerifiedTeachingTarget(f"target-{i}", "words", f"train/words/{i}", VerifierKind.DETERMINISTIC)
        for i in range(3)
    )
    decision = TeacherDecisionEngine().decide(
        TeacherContext(curriculum(), profile_for_words(ConceptStatus.UNKNOWN), response, targets)
    )
    assert decision.action is TeachingAction.INTRODUCE_CONCEPT
    assert decision.update_target_ids == ()
