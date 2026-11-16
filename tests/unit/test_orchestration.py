import pytest

from mentra.orchestration.runner import (
    EvaluationResult,
    InstructionalMaterial,
    LessonRunner,
)
from mentra.teachers import (
    AssistanceLevel,
    ConceptEvidence,
    ConceptObjective,
    ConceptStatus,
    CurriculumContext,
    ErrorKind,
    LearnerProfile,
    RuleBasedTeacher,
    StudentResponse,
    TeacherContext,
    TeacherDecisionEngine,
    TeachingAction,
    TeachingDecision,
    TeachingStrategy,
    IllustrationMode,
    VerifiedTeachingTarget,
    VerifierKind,
)


def context(profile=None, response=None, targets=()):
    curriculum = CurriculumContext(
        objectives=(ConceptObjective("numbers", "Recognize and order numbers"),),
        active_concept_id="numbers",
    )
    return TeacherContext(curriculum, profile or LearnerProfile(), response, targets)


class Provider:
    def provide(self, decision):
        return InstructionalMaterial(decision.target_concept_id, "Try this task", "A short explanation")


class Student:
    def __init__(self):
        self.calls = 0

    def attempt(self, student_id, checkpoint_sha256, material):
        self.calls += 1
        return "private raw student answer"


class Evaluator:
    def __init__(self):
        self.calls = 0

    def evaluate(self, decision, material, answer, learner):
        assert answer == "private raw student answer"
        self.calls += 1
        if self.calls == 1:
            profile = LearnerProfile(concepts=(
                ConceptEvidence("numbers", ConceptStatus.ATTEMPTED, attempts=1),
            ))
            response = StudentResponse(
                "numbers", False, AssistanceLevel.NONE, 1, ErrorKind.UNKNOWN,
            )
        else:
            profile = LearnerProfile(concepts=(
                ConceptEvidence(
                    "numbers", ConceptStatus.GUIDED, attempts=2, guided_attempts=1,
                ),
            ))
            response = StudentResponse("numbers", True, AssistanceLevel.HINT, 2)
        return EvaluationResult(response, profile)


class Progression:
    def __init__(self, qualifies):
        self.qualifies = qualifies

    def independently_qualifies(self, context, checkpoint_sha256):
        self.checkpoint_sha256 = checkpoint_sha256
        return self.qualifies


def test_runner_orders_instruction_attempt_and_independent_evaluation_without_logging_answer():
    student = Student()
    evaluator = Evaluator()
    runner = LessonRunner(
        TeacherDecisionEngine(RuleBasedTeacher()), Provider(), student, evaluator,
        Progression(False),
    )
    result = runner.run("student-v2", context(), initial_checkpoint_sha256="a" * 64, initial_weights_sha256="b" * 64, max_turns=2)

    assert result.status == "turn_limit_reached"
    assert student.calls == evaluator.calls == 2
    assert [event.kind for event in result.trace] == [
        "teacher_decision", "instruction_presented", "independent_evaluation",
        "teacher_decision", "instruction_presented", "independent_evaluation",
    ]
    assert "private raw student answer" not in repr(result.trace)
    assert result.context.latest_response.correct is True
    assert result.context.learner.status("numbers") is ConceptStatus.GUIDED


def test_teacher_cannot_self_certify_progression():
    profile = LearnerProfile(concepts=(
        ConceptEvidence(
            "numbers", ConceptStatus.RETENTION_VERIFIED, attempts=3,
            guided_attempts=1, independent_attempts=1, transfer_passes=1,
            retention_passes=1,
        ),
    ))
    runner = LessonRunner(
        TeacherDecisionEngine(), Provider(), Student(), Evaluator(),
        Progression(False),
    )
    result = runner.run("student-v2", context(profile), initial_checkpoint_sha256="a" * 64, initial_weights_sha256="b" * 64, max_turns=2)

    assert result.status == "progression_blocked"
    assert result.trace[-1].kind == "progression_blocked"


def test_update_request_fails_closed_without_training_port():
    targets = tuple(
        VerifiedTeachingTarget(
            f"target-{index}", "numbers", f"train/numbers/{index}", VerifierKind.DETERMINISTIC,
        )
        for index in range(3)
    )

    class UpdateTeacher:
        def propose(self, teacher_context):
            return TeachingDecision(
                objective_id="numbers", action=TeachingAction.REQUEST_WEIGHT_UPDATE,
                target_concept_id="numbers", strategy=TeachingStrategy.NONE,
                illustration_mode=IllustrationMode.NONE, association_ids=(),
                instructional_brief="Apply verified micro-sequence.",
                rationale="Three independently verified targets are ready.",
                update_target_ids=tuple(item.target_id for item in teacher_context.pending_verified_targets),
            )

    profile = LearnerProfile(concepts=(
        ConceptEvidence("numbers", ConceptStatus.GUIDED, attempts=2, guided_attempts=1),
    ))
    runner = LessonRunner(
        TeacherDecisionEngine(UpdateTeacher()), Provider(), Student(), Evaluator(),
        Progression(False), trainer=None,
    )
    with pytest.raises(RuntimeError, match="no safe training port"):
        runner.run("student-v2", context(profile, targets=targets), initial_checkpoint_sha256="a" * 64, initial_weights_sha256="b" * 64, max_turns=1)


def test_runner_rejects_instruction_provider_changing_teacher_target():
    class WrongProvider:
        def provide(self, decision):
            return InstructionalMaterial("different-concept", "Try this", "Not the selected concept")

    runner = LessonRunner(
        TeacherDecisionEngine(), WrongProvider(), Student(), Evaluator(), Progression(False),
    )
    with pytest.raises(ValueError, match="changed the teacher-selected concept"):
        runner.run("student-v2", context(), initial_checkpoint_sha256="a" * 64, initial_weights_sha256="b" * 64, max_turns=1)



def test_progression_verifier_requires_checkpoint_bound_transfer_and_retention_evidence():
    from mentra.interfaces.adaptive import CurriculumProgressionVerifier

    class Assessor:
        def assess(self, teacher_context, checkpoint_sha256):
            return {
                "checkpoint_sha256": checkpoint_sha256,
                "concept_id": "numbers",
                "transfer_passed": True,
                "retention_passed": False,
            }

    profile = LearnerProfile(concepts=(
        ConceptEvidence(
            "numbers", ConceptStatus.RETENTION_VERIFIED, attempts=3,
            guided_attempts=1, independent_attempts=1, transfer_passes=1,
            retention_passes=1,
        ),
    ))
    verifier = CurriculumProgressionVerifier(Assessor())
    assert verifier.independently_qualifies(context(profile), "a" * 64) is False
    assert CurriculumProgressionVerifier().independently_qualifies(context(profile), "a" * 64) is False


def test_progression_verifier_rejects_evidence_for_a_different_checkpoint():
    from mentra.interfaces.adaptive import CurriculumProgressionVerifier

    class Assessor:
        def assess(self, teacher_context, checkpoint_sha256):
            return {
                "checkpoint_sha256": "b" * 64,
                "concept_id": "numbers",
                "transfer_passed": True,
                "retention_passed": True,
            }

    profile = LearnerProfile(concepts=(
        ConceptEvidence(
            "numbers", ConceptStatus.RETENTION_VERIFIED, attempts=3,
            guided_attempts=1, independent_attempts=1, transfer_passes=1,
            retention_passes=1,
        ),
    ))
    assert CurriculumProgressionVerifier(Assessor()).independently_qualifies(
        context(profile), "a" * 64,
    ) is False


def test_session_records_are_answer_free_hash_chained_and_tamper_evident(tmp_path):
    from mentra.orchestration.sessions import append_session_record, read_session_records, session_report

    student = Student()
    runner = LessonRunner(
        TeacherDecisionEngine(), Provider(), student, Evaluator(), Progression(False),
    )
    result = runner.run(
        "student-v2", context(), initial_checkpoint_sha256="a" * 64,
        initial_weights_sha256="b" * 64, max_turns=1,
    )
    report = session_report(result)
    assert "private raw student answer" not in repr(report)
    assert report["objective_id"] == "numbers"
    assert report["checkpoint_sha256"] == "a" * 64

    log = tmp_path / "sessions.jsonl"
    first = append_session_record(log, result)
    second = append_session_record(log, result)
    assert second["previous_record_sha256"] == first["record_sha256"]
    records = read_session_records(log)
    assert [row["record_sha256"] for row in records] == [
        first["record_sha256"], second["record_sha256"],
    ]
    raw = log.read_bytes()
    assert b"private raw student answer" not in raw
    log.write_bytes(raw.replace(first["record_sha256"].encode(), b"f" * 64, 1))
    with pytest.raises(ValueError, match="chain is broken"):
        read_session_records(log)


def test_session_records_reject_incomplete_or_typed_results():
    from mentra.orchestration.sessions import session_report

    with pytest.raises(TypeError, match="typed SessionResult"):
        session_report({"student_id": "student-v2"})
