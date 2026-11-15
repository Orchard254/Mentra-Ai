"""Read-side CLI roundtrip: the native student commands remain unchanged."""
import json
from mentra.interfaces.cli import main, parser


def test_reading_cli_roundtrip(tmp_path, capsys):
    source = tmp_path / "chapter.txt"
    source.write_text("# Log\nThe cow eats grass daily in the meadow.\nThe goat eats grass every morning.\n", encoding="utf8")
    db = tmp_path / "observations.sqlite"
    assert main(["read", "--file", str(source), "--source", "sample", "--db", str(db)]) == 0
    read = json.loads(capsys.readouterr().out)
    assert read["observations"] == 2
    assert main(["recall", "--source", "sample", "--db", str(db)]) == 0
    remembered = json.loads(capsys.readouterr().out)
    assert len(remembered) == 2
    assert "original" not in remembered[0]
    assert main(["review-reading", "--source", "sample", "--db", str(db)]) == 0
    review = json.loads(capsys.readouterr().out)
    assert review["gaps_repaired"] == 2
    assert main(["reading-patterns", "--source", "sample", "--db", str(db)]) == 0
    patterns = json.loads(capsys.readouterr().out)
    assert all(item["state"] == "provisional_not_truth" for item in patterns)
    assert main(["inspect-reading", "--id", str(remembered[0]["id"]), "--db", str(db)]) == 0
    original = json.loads(capsys.readouterr().out)
    assert "cow eats grass" in original["original"]


def test_existing_academy_and_model_commands_are_preserved():
    import argparse
    sub = next(a for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    commands = sub.choices
    assert {"train", "generate", "doctor", "evaluate", "academy-train", "academy-evaluate"} <= set(commands)
    assert {"read", "recall", "review-reading", "reading-patterns", "inspect-reading"} <= set(commands)
