import pytest

from mentra.artifacts.language import load
from mentra.curriculum.planner import accepted, register_root
from mentra.teachers.contracts import VerifiedTeachingTarget, VerifierKind
from mentra.training.language import LanguageOptions
from mentra.training.teacher_updates import NativeTeacherMicroTrainer


def test_readout_alignment_is_opt_in_and_bounded():
    # Default keeps the locked V2 objective unchanged.
    assert LanguageOptions().readout_alignment == 0.0
    assert LanguageOptions(readout_alignment=0.1).readout_alignment == 0.1
    with pytest.raises(ValueError, match="readout alignment"):
        LanguageOptions(readout_alignment=-0.1)
    with pytest.raises(ValueError, match="readout alignment"):
        LanguageOptions(readout_alignment=1.5)


def targets_for(docs, concept, prefix):
    rows = [row for row in docs if row["stage"] == "sentences" and row["split"] == "train"][:3]
    assert len(rows) == 3
    return tuple(
        VerifiedTeachingTarget(
            f"{prefix}-{index}", concept, row["id"], VerifierKind.CURRICULUM_ANSWER_KEY,
        )
        for index, row in enumerate(rows)
    )


def test_native_teacher_micro_updates_preserve_one_v2_student_optimizer_and_accepted_parent(
    trained_language, tmp_path,
):
    docs, tokenizer, root = trained_language
    for row in docs:
        if row["stage"] == "sentences":
            row["concept_id"] = "sentence-construction"
    ledger = tmp_path / "ledger"
    parent = register_root(root["checkpoint"], ledger)
    options = LanguageOptions(
        profile="smoke", stages=("sentences",), lesson_id="V2/sentences-teacher-micro",
        total_steps=2, eval_every=1, sequence_length=16,
    )
    first_targets = targets_for(docs, "sentence-construction", "guided")
    second_targets = targets_for(docs, "sentence-construction", "independent")
    trainer = NativeTeacherMicroTrainer(
        docs, tokenizer, tmp_path / "micro-candidate", options, ledger,
        first_targets + second_targets,
    )

    first = trainer.apply_update(
        "native-student", parent["checkpoint_sha256"], parent["weights_sha256"], first_targets,
    )
    second = trainer.apply_update(
        "native-student", first.child_checkpoint_sha256, first.child_weights_sha256, second_targets,
    )

    candidate = load(trainer.checkpoint_path)
    assert candidate["step"] == 2
    assert candidate["global_step"] == load(root["checkpoint"])["global_step"] + 2
    assert candidate["weights_sha256"] == second.child_weights_sha256
    assert candidate["parent"]["sha256"] == parent["checkpoint_sha256"]
    assert candidate["initial_weights_sha256"] == parent["weights_sha256"]
    assert [item["sequence"] for item in candidate["instructional_updates"]] == [1, 2]
    assert candidate["instructional_updates"][0]["target_ids"] == ["guided-0", "guided-1", "guided-2"]
    assert candidate["instructional_updates"][1]["target_ids"] == [
        "independent-0", "independent-1", "independent-2",
    ]
    assert candidate["replay_policy_percent"] == 15
    assert candidate["replay_presented"] > 0
    assert candidate["optimizer"]["state"]
    assert all(int(state["step"]) == 2 for state in candidate["optimizer"]["state"].values())
    assert first.parent_checkpoint_sha256 == parent["checkpoint_sha256"]
    assert second.parent_checkpoint_sha256 == first.child_checkpoint_sha256
    assert first.optimizer_steps == second.optimizer_steps == 1
    assert accepted(ledger)["digest"] == parent["digest"]
    assert load(parent["checkpoint"])["weights_sha256"] == parent["weights_sha256"]


def test_native_teacher_micro_trainer_rejects_wrong_lineage_and_unverified_sources(
    trained_language, tmp_path,
):
    docs, tokenizer, root = trained_language
    for row in docs:
        if row["stage"] == "sentences":
            row["concept_id"] = "sentence-construction"
    ledger = tmp_path / "ledger"
    parent = register_root(root["checkpoint"], ledger)
    target = targets_for(docs, "sentence-construction", "target")[0]
    bad = VerifiedTeachingTarget(
        "outside", "sentence-construction", "not-a-train-source", VerifierKind.CURRICULUM_ANSWER_KEY,
    )
    trainer = NativeTeacherMicroTrainer(
        docs, tokenizer, tmp_path / "candidate",
        LanguageOptions(
            profile="smoke", stages=("sentences",), lesson_id="V2/sentences-unsafe",
            total_steps=1, eval_every=1, sequence_length=16,
        ),
        ledger, (target, bad),
    )
    with pytest.raises(ValueError, match="active candidate lineage"):
        trainer.apply_update("student", "f" * 64, parent["weights_sha256"], (target,))
    with pytest.raises(ValueError, match="authorized current-lesson TRAIN"):
        trainer.apply_update("student", parent["checkpoint_sha256"], parent["weights_sha256"], (bad,))
    assert accepted(ledger)["digest"] == parent["digest"]
