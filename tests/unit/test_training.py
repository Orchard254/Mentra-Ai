"""Unit gate: training configuration input validation."""
from pathlib import Path
import pytest
from mentra.training.trainer import TrainOptions, train


def test_reject_invalid_optimizer_budget_before_loading_data(tmp_path: Path):
    with pytest.raises(ValueError, match="steps"):
        train(TrainOptions(train_file=tmp_path / "none.txt", val_file=tmp_path / "bad.txt", output_dir=tmp_path / "run", max_steps=0))
