"""CLI contract test for native scratch reading rehearsal, not Academy promotion."""
import argparse
import json

import pytest
from mentra.interfaces.cli import main, parser
from mentra.memory.continual import ReadingMemory


def test_native_reading_training_command_preserves_academy_cli():
    sub = next(x.choices for x in parser()._actions if isinstance(x, argparse._SubParsersAction))
    assert {"train", "generate", "doctor", "academy-train", "reading-train"} <= set(sub)
    args = parser().parse_args([
        "reading-train", "--db", "example.sqlite", "--train-sources", "a", "b",
        "--val-sources", "c", "--output-dir", "candidate", "--steps", "2",
    ])
    assert args.research_only is False
    assert args.train_sources == ["a", "b"] and args.val_sources == ["c"]


def test_cli_trains_native_candidate_without_accessing_f1(tmp_path, capsys):
    database = tmp_path / "observations.sqlite"
    reader = ReadingMemory(database)
    train_sources, val_sources = [], []
    for i in range(12):
        source = f"s{i:02}"
        reader.read(f"The creature{i:02} is a forest cat that hides in branches.", source)
        (train_sources if i < 8 else val_sources).append(source)
    # Train split requires >=2 distinct self-supervised targets; add a different phrase.
    for i in range(4):
        source = f"extra{i:02}"
        reader.read(f"The creaturez{i:02} is a mountain fox that lives in cliffs.", source)
        train_sources.append(source)
    output = tmp_path / "candidate"
    args = ["reading-train", "--db", str(database), "--train-sources", *train_sources,
            "--val-sources", *val_sources, "--output-dir", str(output), "--steps", "2"]
    with pytest.raises(ValueError, match="research-only"):
        main(args)
    assert main(args + ["--research-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["disposition"] == "research_only_unaccepted_scratch_candidate"
    assert result["native_weight_sha_before"] != result["native_weight_sha_after"]
    assert result["accepted_f1_accessed"] is False
    assert (output / "scratch-reading-candidate.pt").is_file()
