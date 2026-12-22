"""Unit gates for the single public student command surface."""
import argparse

from mentra.cli import main, parser
from mentra.interfaces.cli import main as implementation


def _root_commands():
    return next(
        action.choices
        for action in parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )


def test_cli_routes_to_one_maintained_implementation():
    assert main is implementation
    assert set(_root_commands()) == {"v2"}


def test_single_student_command_exposes_curriculum_operations():
    commands = _root_commands()["v2"]
    operations = next(
        action.choices
        for action in commands._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    assert {
        "train",
        "recover",
        "accept-root",
        "continue",
        "review-candidate",
        "evaluate",
        "generate",
        "adaptive-lesson",
        "probe",
        "export-lineage",
        "restore-ledger",
    } <= set(operations)
    assert not ({'academy-run', 'academy-practice'} & set(operations))


def test_archived_v1_commands_are_not_public_entry_points():
    for command in ("foundation-train", "foundation-repair", "foundation-scaffold"):
        try:
            parser().parse_args([command])
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError(f"archived V1 command remains publicly available: {command}")
