from mentra.orchestration.runner import (
    EvaluationResult,
    InstructionalMaterial,
    LessonRunner,
    MicroUpdateResult,
)
from mentra.teachers import (
    AssistanceLevel,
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


def test_micro_update_extends_the_same_student_checkpoint_lineage():
    targets = tuple(
        VerifiedTeachingTarget(
            f"verified-{index}", "numbers", f"authorized/train/numbers/{index}",
            VerifierKind.CURRICULUM_ANSWER_KEY,
        )
        for index in range(3)
    )
    profile = LearnerProfile(concepts=(
        ConceptEvidence("numbers", ConceptStatus.GUIDED, attempts=2, guided_attempts=1),
    ))
    curriculum = CurriculumContext(
        (ConceptObjective("numbers", "Recognize and order numbers"),), "numbers",
    )
    context = TeacherContext(curriculum, profile, pending_verified_targets=targets)

    class TwoStepTeacher:
        calls = 0

        def propose(self, teacher_context):
            self.calls += 1
            if self.calls == 1:
                return TeachingDecision(
                    "numbers", TeachingAction.REQUEST_WEIGHT_UPDATE, "numbers",
                    TeachingStrategy.NONE, IllustrationMode.NONE, (),
                    "Apply the verified micro-sequence.", "Three verified targets are ready.",
                    tuple(item.target_id for item in teacher_context.pending_verified_targets),
                )
            return TeachingDecision(
                "numbers", TeachingAction.INTRODUCE_CONCEPT, "numbers",
                TeachingStrategy.WORKED_EXAMPLE, IllustrationMode.SYMBOLIC, (),
                "Continue with a fresh example.", "The update completed; reassess independently.",
            )

    class Trainer:
        def apply_update(self, student_id, parent_checkpoint_sha256, parent_weights_sha256, selected):
            assert student_id == "one-native-student"
            assert parent_checkpoint_sha256 == "a" * 64
            assert parent_weights_sha256 == "b" * 64
            assert {item.target_id for item in selected} == {item.target_id for item in targets}
            return MicroUpdateResult(
                student_id, tuple(item.target_id for item in selected),
                "a" * 64, "c" * 64, "b" * 64, "d" * 64, 2,
            )

    class Provider:
        def provide(self, decision):
            return InstructionalMaterial("numbers", "Try a new number task", "Fresh example")

    class Student:
        def attempt(self, student_id, checkpoint_sha256, material):
            assert checkpoint_sha256 == "c" * 64
            return "five"

    class Evaluator:
        def evaluate(self, decision, material, answer, learner):
            updated = LearnerProfile(concepts=(
                ConceptEvidence("numbers", ConceptStatus.ATTEMPTED, attempts=1),
            ))
            return EvaluationResult(
                StudentResponse("numbers", False, AssistanceLevel.NONE, 1, ErrorKind.UNKNOWN),
                updated,
            )

    class Progression:
        def independently_qualifies(self, teacher_context):
            return False

    runner = LessonRunner(
        TeacherDecisionEngine(TwoStepTeacher()), Provider(), Student(), Evaluator(),
        Progression(), Trainer(),
    )
    result = runner.run(
        "one-native-student", context,
        initial_checkpoint_sha256="a" * 64,
        initial_weights_sha256="b" * 64,
        max_turns=2,
    )

    assert result.checkpoint_sha256 == "c" * 64
    assert result.weights_sha256 == "d" * 64
    assert result.context.pending_verified_targets == ()
    assert [event.kind for event in result.trace] == [
        "teacher_decision", "micro_update_applied", "teacher_decision",
        "instruction_presented", "independent_evaluation",
    ]
