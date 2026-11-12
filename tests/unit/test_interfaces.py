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
def test_public_academy_probe_command_is_read_only_development():
    p = parser()
    commands = next(action.choices for action in p._actions
                    if isinstance(action, argparse._SubParsersAction))
    assert "academy-probe" in commands
    args = p.parse_args(["academy-probe", "--checkpoint", "student.pt",
                         "--exercises", "public.jsonl", "--split", "train"])
    assert args.cmd == "academy-probe"
    assert args.limit == 0
    assert args.max_answer_bytes == 24
