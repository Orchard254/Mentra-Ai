from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import load
from mentra.orchestration.runner import EvaluationResult, InstructionalMaterial, LessonRunner
from mentra.curriculum.planner import register_root
from mentra.teachers import (
    AssistanceLevel,
    ConceptEvidence,
    ConceptObjective,
    ConceptStatus,
    CurriculumContext,
    LearnerProfile,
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
from mentra.training.language import LanguageOptions
from mentra.training.teacher_updates import NativeTeacherMicroTrainer


def test_lesson_runner_executes_native_v2_micro_update_before_next_student_attempt(
    trained_language, tmp_path,
):
    docs, tokenizer, root = trained_language
    for row in docs:
        if row["stage"] == "sentences":
            row["concept_id"] = "sentence-construction"
    ledger = tmp_path / "ledger"
    parent = register_root(root["checkpoint"], ledger)
    targets = tuple(
        VerifiedTeachingTarget(
            f"lesson-target-{index}", "sentence-construction", row["id"],
            VerifierKind.CURRICULUM_ANSWER_KEY,
        )
        for index, row in enumerate(
            [doc for doc in docs if doc["stage"] == "sentences" and doc["split"] == "train"][:3]
        )
    )
    context = TeacherContext(
        CurriculumContext(
            (ConceptObjective("sentence-construction", "Construct a simple sentence"),),
            "sentence-construction",
        ),
        LearnerProfile(concepts=(
            ConceptEvidence(
                "sentence-construction", ConceptStatus.GUIDED,
                attempts=2, guided_attempts=1,
            ),
        )),
        pending_verified_targets=targets,
    )
    trainer = NativeTeacherMicroTrainer(
        docs, tokenizer, tmp_path / "candidate",
        LanguageOptions(
            profile="smoke", stages=("sentences",), lesson_id="V2/sentences-runner",
            total_steps=1, eval_every=1, sequence_length=16,
        ),
        ledger, targets,
    )

    class Teacher:
        calls = 0

        def propose(self, current):
            self.calls += 1
            if self.calls == 1:
                return TeachingDecision(
                    "sentence-construction", TeachingAction.REQUEST_WEIGHT_UPDATE,
                    "sentence-construction", TeachingStrategy.NONE, IllustrationMode.NONE, (),
                    "Apply the verified lesson targets.", "The micro-sequence has enough verified targets.",
                    tuple(item.target_id for item in current.pending_verified_targets),
                )
            return TeachingDecision(
                "sentence-construction", TeachingAction.GUIDED_PRACTICE,
                "sentence-construction", TeachingStrategy.SCAFFOLDED_PRACTICE,
                IllustrationMode.NONE, (), "Try a fresh sentence task.", "Reassess after the update.",
            )

    class Provider:
        def provide(self, decision):
            return InstructionalMaterial("sentence-construction", "Write a sentence", "Use a new example.")

    class Student:
        seen_checkpoint = None

        def attempt(self, student_id, checkpoint_sha256, material):
            self.seen_checkpoint = checkpoint_sha256
            assert trainer.checkpoint_path is not None
            assert checkpoint_sha256 == file_sha256(trainer.checkpoint_path)
            return "A bird sings."

    class Evaluator:
        def evaluate(self, decision, material, answer, learner):
            assert answer == "A bird sings."
            return EvaluationResult(
                StudentResponse("sentence-construction", False, AssistanceLevel.NONE, 1),
                learner,
            )

    class Progression:
        def independently_qualifies(self, current):
            return False

    student = Student()
    runner = LessonRunner(
        TeacherDecisionEngine(Teacher()), Provider(), student, Evaluator(),
        Progression(), trainer,
    )
    result = runner.run(
        "native-v2-student", context,
        initial_checkpoint_sha256=parent["checkpoint_sha256"],
        initial_weights_sha256=parent["weights_sha256"],
        max_turns=2,
    )

    assert result.status == "turn_limit_reached"
    assert [event.kind for event in result.trace] == [
        "teacher_decision", "micro_update_applied", "teacher_decision",
        "instruction_presented", "independent_evaluation",
    ]
    assert student.seen_checkpoint == result.checkpoint_sha256
    assert result.weights_sha256 == load(trainer.checkpoint_path)["weights_sha256"]
    assert result.context.pending_verified_targets == ()
