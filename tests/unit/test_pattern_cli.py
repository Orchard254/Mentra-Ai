"""Joined M001 reading CLI: optional explanatory second pass."""
import json

from mentra.interfaces.cli import main, parser


def test_read_then_compare_then_ask(tmp_path, capsys):
    chapter = tmp_path / "chapter.txt"
    chapter.write_text(
        "# Notes\nThe cow eats grass. The goat eats grass.\n",
        encoding="utf-8",
    )
    db = tmp_path / "reading.sqlite"
    assert main(["study-reading", "--file", str(chapter),
                 "--source", "notes", "--db", str(db),
                 "--question", "Does cow eat grass?", "--compare"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["reading"]["observations"] == 2
    assert result["model_weights_updated"] is False
    assert result["question"]["status"] == "source_asserts"
    comparison = result["pattern_rationale"]
    assert comparison["status"] == "provisional_comparison_only"
    assert comparison["counts_by_reason"]["shared_relation_object"] == 1
    assert all("original" not in note for note in result["closed_book"])

    assert main(["compare-reading", "--db", str(db), "--source", "notes",
                 "--limit", "1"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["candidate_pairs"] == 1
    assert len(again["examples"]) == 1
    assert again["examples"][0]["state"] == "provisional_not_truth"


def test_native_commands_remain_and_second_pass_is_opt_in():
    import argparse
    cmds = next(a.choices for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert {"train", "generate", "doctor", "academy-train", "academy-evaluate",
            "read", "study-reading", "ask-reading", "compare-reading"} <= set(cmds)
    args = parser().parse_args(["study-reading", "--file", "chapter.txt", "--source", "x"])
    assert args.compare is False
