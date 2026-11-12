"""Unit gate: training configuration input validation."""
from pathlib import Path
import pytest
from mentra.training.trainer import TrainOptions, train


def test_reject_invalid_optimizer_budget_before_loading_data(tmp_path: Path):
    with pytest.raises(ValueError, match="steps"):
        train(TrainOptions(train_file=tmp_path / "none.txt", val_file=tmp_path / "bad.txt", output_dir=tmp_path / "run", max_steps=0))

import torch

from mentra.artifacts.checkpoints import load_checkpoint
from mentra.data.corpus import Exercise
from mentra.training.trainer import AcademyTrainOptions, academy_batch, train_academy_k0


def test_academy_batch_masks_question_and_hint():
    ex = Exercise("K0-1", "K0", "case_conversion", "train", "worked",
                  "Write lowercase B.", "b", "Convert capital to small.")
    x, y = academy_batch((ex,), 256, torch.device("cpu"))
    answer_positions = (y[0] != -100).nonzero().flatten().tolist()
    assert len(answer_positions) == 2  # 'b' and response terminator only
    assert [int(y[0, i]) for i in answer_positions] == [ord("b"), ord("\n")]
    assert x.shape == y.shape


def test_k0_training_creates_unaccepted_native_candidate(tmp_path: Path):
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2] / "datasets" / "academy" / "k0"
    train = root / "teaching_examples.jsonl"
    val = root / "validation_examples.jsonl"
    output = tmp_path / "candidate"
    report = train_academy_k0(AcademyTrainOptions(train_exercises=train, val_exercises=val,
                                                  output_dir=output, max_steps=2, eval_every=1,
                                                  batch_size=2, d_model=16, n_layers=1,
                                                  n_heads=2, context_size=256, research_only=True))
    assert report["status"] == "candidate_not_graduated"
    assert report["new_optimizer_steps"] == 2
    checkpoint = load_checkpoint(output / "candidate.pt")
    assert checkpoint["academy"]["accepted"] is False
    assert checkpoint["academy"]["lesson_id"] == "K0"
    assert checkpoint["data"]["train_examples"] == 255
    assert (output / "academy-report.json").exists()
    with pytest.raises(ValueError, match="empty"):
        train_academy_k0(AcademyTrainOptions(train_exercises=train, val_exercises=val,
                                             output_dir=output, max_steps=1,
                                             d_model=16, n_layers=1, n_heads=2,
                                             context_size=256, research_only=True))
def test_english_case_training_is_blocked_as_first_lesson(tmp_path: Path):
    root = Path(__file__).resolve().parents[2] / "datasets/academy/k0"
    with pytest.raises(ValueError, match="prerequisite"):
        train_academy_k0(AcademyTrainOptions(
            train_exercises=root / "teaching_examples.jsonl",
            val_exercises=root / "validation_examples.jsonl",
            output_dir=tmp_path / "incorrect-first-lesson",
            max_steps=1,
        ))
    assert not (tmp_path / "incorrect-first-lesson").exists()
