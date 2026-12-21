"""Single public entry point for the maintained native V2 student."""
from __future__ import annotations

import argparse
import json

from .. import __version__


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="mentra",
        description="Train, continue, evaluate and run the one native Mentra student.",
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="cmd", required=True)
    from .language import add_commands
    add_commands(commands)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.cmd != "v2":
        raise ValueError(f"unsupported command: {args.cmd}")
    from .language import execute
    print(json.dumps(execute(args), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
