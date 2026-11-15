"""Exercise maintained CLI entry points for joined M001 reading and source retrieval."""
import json
from mentra.interfaces.cli import main, parser


def test_study_and_ask_cli_share_persistent_evidence(tmp_path, capsys):
    chapter = tmp_path / "farm.txt"
    chapter.write_text(
        "# Farm chapter\nThe cow is an animal.\nThe cow eats grass.\n"
        "The goat is near an animal poster.\n", encoding="utf8"
    )
    db = tmp_path / "observations.sqlite"
    assert main(["study-reading", "--file", str(chapter), "--source", "farm",
                 "--db", str(db), "--question", "Is cow an animal?", "--review"]) == 0
    run = json.loads(capsys.readouterr().out)
    assert run["reading"]["observations"] == 3
    assert run["model_weights_updated"] is False
    assert len(run["closed_book"]) == 3
    assert all("original" not in entry for entry in run["closed_book"])
    assert run["question"]["status"] == "source_asserts"
    assert run["question"]["evidence"][0]["source"] == "farm"
    assert main(["ask-reading", "--db", str(db),
                 "--question", "Is goat an animal?"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["status"] == "insufficient_evidence"
    assert answer["answer"] is None


def test_reading_entry_points_do_not_replace_native_student_commands():
    import argparse
    commands = next(a.choices for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert {"doctor", "train", "generate", "academy-train",
            "academy-evaluate", "read", "recall", "review-reading",
            "reading-patterns", "inspect-reading", "ask-reading", "study-reading"} <= set(commands)
