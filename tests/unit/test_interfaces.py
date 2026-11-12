"""Unit gate: stable publicly documented command syntax."""
import argparse
from mentra.cli import main, parser
from mentra.interfaces.cli import main as implementation


def test_cli_routes_to_one_maintained_implementation():
    assert main is implementation
    command_parsers = [x for x in parser()._actions if isinstance(x, argparse._SubParsersAction)]
    assert len(command_parsers) == 1
    assert {"doctor", "train", "evaluate", "inspect", "generate"} <= set(command_parsers[0].choices)
def test_academy_commands_are_available_without_changing_original_cli():
    commands = next(action.choices for action in parser()._actions
                    if isinstance(action, argparse._SubParsersAction))
    assert "academy-train" in commands
    assert "academy-evaluate" in commands
    assert "train" in commands
    assert "evaluate" in commands

def test_prerequisite_first_commands_are_explicit():
    commands = next(x.choices for x in parser()._actions
                    if isinstance(x, argparse._SubParsersAction))
    for cmd in ("academy-plan", "academy-foundation-train", "academy-foundation-evaluate"):
        assert cmd in commands
    advanced = commands["academy-train"].parse_args([
        "--train-exercises", "old.jsonl", "--val-exercises", "old-val.jsonl",
        "--output-dir", "old-run"
    ])
    assert advanced.research_only is False
    assert main(["academy-plan"]) == 0

def test_same_student_relation_research_requires_explicit_opt_in():
    commands = next(action.choices for action in parser()._actions
                    if isinstance(action, argparse._SubParsersAction))
    assert "academy-relation-train" in commands
    assert "academy-relation-evaluate" in commands
    args = commands["academy-relation-train"].parse_args([
        "--train-file", "a.jsonl", "--val-file", "b.jsonl",
        "--output-dir", "out", "--parent-checkpoint", "p0.pt",
        "--p0-diagnostic", "p0-diag.jsonl"
    ])
    assert args.research_only is False
