"""Unit gate: stable publicly documented command syntax."""
import argparse
from mentra.cli import main, parser
from mentra.interfaces.cli import main as implementation


def test_cli_routes_to_one_maintained_implementation():
    assert main is implementation
    command_parsers = [x for x in parser()._actions if isinstance(x, argparse._SubParsersAction)]
    assert len(command_parsers) == 1
    assert {"doctor", "train", "evaluate", "inspect", "generate"} <= set(command_parsers[0].choices)
